#include <climits>
#include <cstdlib>
#include <cstring>
#include "bf16.h"
#include "convrot_kernel.h"
#if defined(SD_CUDA_VENDOR_HIP)
#include <type_traits>
#include "hip_wmma_layout.cuh"
#endif
#include "core/ggml_extensions.h"
#include "core/indexed_modulation.h"
#include "rms_affine.h"

namespace SD_CUDA_NAMESPACE {
    namespace sd_rms_affine {
        constexpr int reduction_width  = 32;
        constexpr int small_threads    = 256;
        constexpr int wide_threads     = 1024;
        constexpr int items_per_thread = 8;
        constexpr int max_width        = wide_threads * items_per_thread;
        static_assert(wide_threads <= reduction_width * reduction_width);
        static_assert(wide_threads <= small_threads * items_per_thread);

        static bool supported_width(int64_t width) {
            return width >= reduction_width && width <= max_width;
        }

        static bool disabled() {
            static const bool value = [] {
                const char* fusion = std::getenv("GGML_CUDA_DISABLE_FUSION");
                return fusion && std::atoi(fusion);
            }();
            return value;
        }

        static bool f32(const ggml_tensor* t) {
            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
        }

        static int modulate_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (disabled() || first + 2 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* norm     = ggml_graph_node(g, first);
            const auto* affine   = ggml_graph_node(g, first + 1);
            const auto* modulate = ggml_graph_node(g, first + 2);
            const bool indexed   = ggml_ext_op_get(modulate) == sd_ggml_indexed_modulation_op(false);
            if (norm->op != GGML_OP_RMS_NORM || affine->op != GGML_OP_MUL || affine->src[0] != norm ||
                (!indexed && !sd_ggml_modulate_describe(modulate)) || modulate->src[0] != affine)
                return 0;
            const auto* x = norm->src[0];
            if (!f32(x) || !f32(norm) || !f32(affine) || !supported_width(x->ne[0]) ||
                ggml_nrows(x) > INT_MAX || !ggml_are_same_shape(x, norm) || !ggml_are_same_shape(x, affine))
                return 0;
            for (const auto* parameter : {affine->src[1], modulate->src[1], modulate->src[2]}) {
                if (parameter == norm || parameter == affine)
                    return 0;
                if (parameter && (!indexed || parameter == affine->src[1]) &&
                    (!f32(parameter) || parameter->ne[0] != x->ne[0] || ggml_nelements(parameter) != x->ne[0]))
                    return 0;
            }
            return affine->src[1] ? modulate_nodes : 0;
        }

        static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (disabled() || first + 3 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* norm   = ggml_graph_node(g, first);
            const auto* affine = ggml_graph_node(g, first + 1);
            const auto* mul    = ggml_graph_node(g, first + 2);
            const auto* add    = ggml_graph_node(g, first + 3);
            if (norm->op != GGML_OP_RMS_NORM || affine->op != GGML_OP_MUL || affine->src[0] != norm ||
                mul->op != GGML_OP_MUL || mul->src[0] != affine || add->op != GGML_OP_ADD ||
                (add->src[0] != mul && add->src[1] != mul))
                return 0;
            const auto* x        = norm->src[0];
            const auto* residual = add->src[0] == mul ? add->src[1] : add->src[0];
            return f32(x) && f32(affine->src[1]) && f32(mul->src[1]) && f32(residual) && f32(add) &&
                           supported_width(x->ne[0]) && ggml_nrows(x) <= INT_MAX &&
                           ggml_nelements(affine->src[1]) == x->ne[0] && ggml_nelements(mul->src[1]) == x->ne[0] &&
                           affine->src[1]->ne[0] == x->ne[0] && mul->src[1]->ne[0] == x->ne[0] &&
                           residual != mul && ggml_are_same_shape(residual, x) && ggml_are_same_shape(add, x)
                       ? residual_nodes
                       : 0;
        }

        static void optimize(ggml_backend_dev_t, ggml_cgraph* graph, void*) {
            if (disabled())
                return;
            for (int i = 2; i < ggml_graph_n_nodes(graph); ++i) {
                const auto* mul = ggml_graph_node(graph, i);
                if (!sd_ggml_modulate_describe(mul) && ggml_ext_op_get(mul) != sd_ggml_indexed_modulation_op(false)) {
                    if (i + 1 >= ggml_graph_n_nodes(graph))
                        continue;
                    const auto* add = ggml_graph_node(graph, i + 1);
                    if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || (add->src[0] != mul && add->src[1] != mul))
                        continue;
                }
                const auto* affine = mul->src[0];
                if (!affine || affine->op != GGML_OP_MUL || !affine->src[0] || affine->src[0]->op != GGML_OP_RMS_NORM)
                    continue;
                for (int j = i - 2; j >= 0 && j >= i - 32; --j) {
                    if (ggml_graph_node(graph, j) == affine->src[0] && ggml_graph_node(graph, j + 1) == affine) {
                        if (j + 2 < i)
                            ggml_ext_graph_delay(graph, j, 2, i);
                        break;
                    }
                }
            }
        }

        static __device__ __forceinline__ float warp_sum(float value) {
            for (int offset = reduction_width / 2; offset > 0; offset >>= 1)
                value = __fadd_rn(value, cuda_shuffle_xor(value, offset, reduction_width));
            return value;
        }

        enum class Kind { Residual,
                          SelfResidual,
                          Modulate };

        struct Operation {
            Kind kind = Kind::Residual;
            const ggml_tensor* input;
            const ggml_tensor* weight;
            const ggml_tensor* gate;
            const ggml_tensor* residual = nullptr;
            const ggml_tensor* shift    = nullptr;
            const ggml_tensor* indices  = nullptr;
            ggml_tensor* output;
            float eps;
        };

        static Operation describe(ggml_tensor* const* nodes, int count) {
            Operation op;
            op.input  = nodes[0]->src[0];
            op.weight = nodes[1]->src[1];
            op.gate   = nodes[2]->src[1];
            op.output = nodes[count - 1];
            std::memcpy(&op.eps, nodes[0]->op_params, sizeof(op.eps));
            if (count == modulate_nodes) {
                op.kind    = Kind::Modulate;
                op.shift   = op.output->src[2];
                op.indices = op.output->src[3];
            } else {
                op.residual = op.output->src[0] == nodes[2] ? op.output->src[1] : op.output->src[0];
                if (op.residual == nodes[1]) {
                    op.kind     = Kind::SelfResidual;
                    op.residual = nullptr;
                }
            }
            return op;
        }

        template <int Block, int Groups, Kind Op, typename T>
        static __global__ void kernel(const float* x, const float* weight, const float* gate, const float* residual, const float* shift, T* dst, int width, float eps, const int32_t* ids, int64_t stride) {
            const int col0     = threadIdx.x;
            const int64_t base = int64_t(blockIdx.x) * width;
            if constexpr (Op == Kind::Modulate) {
                if (ids) {
                    const int64_t offset = ids[blockIdx.x] * stride;
                    gate += offset;
                    shift += offset;
                }
            }
            float values[Groups][items_per_thread];
            __shared__ float sums[wide_threads / reduction_width];
            const int lane = col0 % reduction_width;
#pragma unroll
            for (int group = 0; group < Groups; ++group) {
                float sum = 0.f;
                for (int j = 0, col = col0 + group * Block; col < width; ++j, col += Block * Groups) {
                    values[group][j] = x[base + col];
                    sum              = __fmaf_rn(values[group][j], values[group][j], sum);
                }
                sum = warp_sum(sum);
                if (lane == 0)
                    sums[(col0 + group * Block) / reduction_width] = sum;
            }
            // Groups preserve the native reduction tree when using fewer physical threads.
            __syncthreads();
            const float sum   = warp_sum(lane < Block * Groups / reduction_width ? sums[lane] : 0.f);
            const float scale = rsqrtf(sum / width + eps);
#pragma unroll
            for (int group = 0; group < Groups; ++group) {
                for (int j = 0, col = col0 + group * Block; col < width; ++j, col += Block * Groups) {
                    float value = __fmul_rn(__fmul_rn(scale, values[group][j]), weight[col]);
                    if constexpr (Op == Kind::Modulate) {
                        value = __fadd_rn(value, __fmul_rn(value, gate[col]));
                        if (shift)
                            value = __fadd_rn(value, shift[col]);
                    } else {
                        const float r = Op == Kind::SelfResidual ? value : residual[base + col];
                        value         = __fadd_rn(__fmul_rn(value, gate[col]), r);
                    }
#if defined(SD_CUDA_VENDOR_HIP)
                    // Keep the FP32 rounding before narrowing the residual to half.
                    if constexpr (Op != Kind::Modulate && std::is_same_v<T, half>)
                        asm("" : "+v"(value));
                    if constexpr (Op == Kind::Modulate && !std::is_same_v<T, float>)
                        dst[wmma::panel(blockIdx.x, col, width) * wmma::block_elements + col % wmma::block_elements] = T(value);
                    else
#endif
                        dst[base + col] = T(value);
                }
            }
        }

        static uintptr_t address(const ggml_tensor* tensor) {
            size_t offset = 0;
            while (tensor && !tensor->data && tensor->view_src) {
                offset += tensor->view_offs;
                tensor = tensor->view_src;
            }
            return tensor && tensor->data ? reinterpret_cast<uintptr_t>(tensor->data) + offset : 0;
        }
        static bool overlaps(const ggml_tensor* a, const ggml_tensor* b) {
            if (!b)
                return false;
            const auto x = address(a), y = address(b);
            if (!x || !y)
                return false;
            return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
        }
        static bool needs_scratch(const Operation& op) {
            const auto* dst = op.output;
            return (overlaps(dst, op.input) && address(dst) != address(op.input)) ||
                   (overlaps(dst, op.residual) && address(dst) != address(op.residual)) ||
                   overlaps(dst, op.weight) || overlaps(dst, op.gate) || overlaps(dst, op.shift) || overlaps(dst, op.indices);
        }

        static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* workspace, void*) {
            const auto op    = describe(nodes, count);
            const auto* dst  = op.output;
            const bool fresh = !dst->data && !dst->buffer && !dst->view_src;
            // Fresh outputs may reuse the residual elementwise; external inputs stay live.
            *workspace = fresh || (dst->data && !needs_scratch(op)) ? 0 : ggml_nbytes(dst);
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void*, void*) {}

        template <typename T, Kind Op>
        static CUDAError launch(CUDAStream stream, const Operation& op, T* output) {
            auto compute = kernel<small_threads, 1, Op, T>;
            int threads  = small_threads;
            if (op.input->ne[0] >= wide_threads) {
                if constexpr (Op == Kind::Modulate) {
                    constexpr int groups = 2;
                    compute              = kernel<wide_threads / groups, groups, Op, T>;
                    threads              = wide_threads / groups;
                } else {
                    compute = kernel<wide_threads, 1, Op, T>;
                    threads = wide_threads;
                }
            }
            compute<<<unsigned(ggml_nrows(op.input)), threads, 0, stream>>>(
                static_cast<const float*>(op.input->data), static_cast<const float*>(op.weight->data),
                static_cast<const float*>(op.gate->data), op.residual ? static_cast<const float*>(op.residual->data) : nullptr,
                op.shift ? static_cast<const float*>(op.shift->data) : nullptr, output, int(op.input->ne[0]), op.eps,
                op.indices ? static_cast<const int32_t*>(op.indices->data) : nullptr, op.gate->nb[1] / sizeof(float));
            return cuda_last_error();
        }

        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            const auto op    = describe(nodes, count);
            auto* dst        = op.output;
            const bool alias = needs_scratch(op);
            if (alias && !execution->workspace)
                return GGML_STATUS_FAILED;
            auto* output      = static_cast<float*>(alias ? ggml_backend_buffer_get_base(execution->workspace) : dst->data);
            const auto stream = static_cast<CUDAStream>(context.stream);
            CUDAError error   = cuda_invalid_value;
            switch (op.kind) {
                case Kind::Residual:
                    error = launch<float, Kind::Residual>(stream, op, output);
                    break;
                case Kind::SelfResidual:
                    error = launch<float, Kind::SelfResidual>(stream, op, output);
                    break;
                case Kind::Modulate:
                    error = launch<float, Kind::Modulate>(stream, op, output);
                    break;
            }
            if (error == cuda_success && alias)
                error = cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream);
            return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        static __device__ __forceinline__ float4 load_float4(const float* row, int i, float) {
            return reinterpret_cast<const float4*>(row)[i];
        }
        static __device__ __forceinline__ float4 load_float4(const half* row, int i, float scale) {
            const uint2 bits = reinterpret_cast<const uint2*>(row)[i];
            const auto* v    = reinterpret_cast<const half2*>(&bits);
            const float2 a = __half22float2(v[0]), b = __half22float2(v[1]);
            return make_float4(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
        }

        template <bool tanh_gate, typename Input>
        static __global__ void rms_affine_convrot_h256(const Input* __restrict__ out,
                                                       const float* __restrict__ residual,
                                                       const float* __restrict__ w_post,
                                                       const float* __restrict__ gate,
                                                       const float* __restrict__ w_pre,
                                                       const float* __restrict__ mod_scale,
                                                       float* __restrict__ x_new,
                                                       int8_t* __restrict__ dst_q,
                                                       float* __restrict__ scales,
                                                       int k,
                                                       int rows,
                                                       float eps_post,
                                                       float eps_pre,
                                                       float out_scale,
                                                       const int32_t* __restrict__ row_ids) {
            constexpr int group_size = 256;
            const int row            = int(blockIdx.x);
            const int tid            = threadIdx.x;
            if (row >= rows)
                return;

            if (row_ids) {
                const int64_t offset = int64_t(row_ids[row]) * k;
                gate += offset;
                mod_scale += offset;
            }

            extern __shared__ float smem[];
            __shared__ float shared_red[32];
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const int k4   = k >> 2;

            const auto* out_row = out + int64_t(row) * k;
            const auto* res4   = reinterpret_cast<const float4*>(residual + int64_t(row) * k);
            const auto* wp4    = reinterpret_cast<const float4*>(w_post);
            const auto* g4     = reinterpret_cast<const float4*>(gate);
            auto* xnew4        = reinterpret_cast<float4*>(x_new + int64_t(row) * k);
            auto* smem4        = reinterpret_cast<float4*>(smem);

            // Pass 1: load `out` once into SMEM and accumulate sum-of-squares for post-norm.
            float sum_post = 0.0f;
            for (int i = tid; i < k4; i += 256) {
                const float4 o = load_float4(out_row, i, out_scale);
                smem4[i]       = o;
                sum_post       = __fmaf_rn(o.x, o.x, sum_post);
                sum_post       = __fmaf_rn(o.y, o.y, sum_post);
                sum_post       = __fmaf_rn(o.z, o.z, sum_post);
                sum_post       = __fmaf_rn(o.w, o.w, sum_post);
            }
            sum_post = warp_sum(sum_post);
            if (lane == 0)
                shared_red[warp] = sum_post;
            __syncthreads();
            const float inv_rms_post = rsqrtf(warp_sum(lane < 8 ? shared_red[lane] : 0.0f) / float(k) + eps_post);
            __syncthreads();

            // Pass 2: compute x_new = residual + gate * (out * inv_rms_post * w_post),
            // write x_new to DRAM and SMEM, and accumulate sum-of-squares for next pre-norm.
            float sum_pre = 0.0f;
            for (int i = tid; i < k4; i += 256) {
                const float4 o  = smem4[i];
                const float4 r  = res4[i];
                const float4 w2 = wp4[i];
                float4 g        = g4[i];
                if constexpr (tanh_gate) {
                    g.x = tanhf(g.x);
                    g.y = tanhf(g.y);
                    g.z = tanhf(g.z);
                    g.w = tanhf(g.w);
                }
                float4 xn;
                xn.x = __fadd_rn(__fmul_rn(__fmul_rn(__fmul_rn(inv_rms_post, o.x), w2.x), g.x), r.x);
                xn.y = __fadd_rn(__fmul_rn(__fmul_rn(__fmul_rn(inv_rms_post, o.y), w2.y), g.y), r.y);
                xn.z = __fadd_rn(__fmul_rn(__fmul_rn(__fmul_rn(inv_rms_post, o.z), w2.z), g.z), r.z);
                xn.w = __fadd_rn(__fmul_rn(__fmul_rn(__fmul_rn(inv_rms_post, o.w), w2.w), g.w), r.w);
                xnew4[i] = xn;
                smem4[i] = xn;
                sum_pre  = __fmaf_rn(xn.x, xn.x, sum_pre);
                sum_pre  = __fmaf_rn(xn.y, xn.y, sum_pre);
                sum_pre  = __fmaf_rn(xn.z, xn.z, sum_pre);
                sum_pre  = __fmaf_rn(xn.w, xn.w, sum_pre);
            }
            sum_pre = warp_sum(sum_pre);
            if (lane == 0)
                shared_red[warp] = sum_pre;
            __syncthreads();
            const float inv_rms_pre = rsqrtf(warp_sum(lane < 8 ? shared_red[lane] : 0.0f) / float(k) + eps_pre);
            __syncthreads();

            // Pass 3: next pre-norm + modulate + H256 rotation + row absmax directly from SMEM.
            float local_max = 0.0f;
            for (int group = warp; group < k / group_size; group += 8) {
                float v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = group * group_size + j * 32 + lane;
                    float val     = __fmul_rn(__fmul_rn(smem[col], inv_rms_pre), w_pre[col]);
                    val           = __fadd_rn(val, __fmul_rn(val, mod_scale[col]));
                    v[j]          = val * (1.0f / 16.0f);
                }
                sd_convrot::rotate_h256(v, lane);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float rot = v[j];
                    smem[group * group_size + j * 32 + lane] = rot;
                    local_max = fmaxf(local_max, fabsf(rot));
                }
            }
            local_max = sd_convrot::warp_reduce_max<32>(local_max);
            if (lane == 0)
                shared_red[warp] = local_max;
            __syncthreads();
            if (warp == 0) {
                local_max = lane < 8 ? shared_red[lane] : 0.0f;
                local_max = sd_convrot::warp_reduce_max<32>(local_max);
                if (lane == 0) {
                    const float row_scale = local_max / 127.0f;
                    shared_red[0]         = row_scale;
                    scales[row]           = row_scale;
                }
            }
            __syncthreads();

            // Pass 4: vectorized char4 INT8 quantization write.
            const float row_scale = shared_red[0];
            const float inv_scale = row_scale == 0.0f ? 0.0f : 1.0f / row_scale;
            auto* dst4            = reinterpret_cast<char4*>(dst_q + int64_t(row) * k);
            for (int i = tid; i < k4; i += 256) {
                const float4 v = smem4[i];
                auto q_elem    = [&](float x) -> signed char {
                    int q = row_scale == 0.0f ? 0 : __float2int_rn(x * inv_scale);
                    return static_cast<signed char>(max(-127, min(127, q)));
                };
                dst4[i] = make_char4(q_elem(v.x), q_elem(v.y), q_elem(v.z), q_elem(v.w));
            }
        }

        static bool convrot_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
            SDRMSAffineConvrotParams params;
            if (!sd_ggml_rms_affine_convrot_describe(dst, &params))
                return false;
            const auto info  = cuda_device_info(device);
            const auto* out  = dst->src[0];
            const int64_t k  = out->ne[0];
            const int64_t r  = ggml_nrows(out);
            return info.device >= 0 && k >= 256 && k % 256 == 0 && r > 0 && r <= INT_MAX &&
                   size_t(k) * sizeof(float) + 256 <= info.shared_memory;
        }

        template <typename Input>
        static ggml_status convrot_launch(CUDAStream stream, ggml_tensor* dst, const Input* out, float out_scale) {
            SDRMSAffineConvrotParams params;
            if (!sd_ggml_rms_affine_convrot_describe(dst, &params))
                return GGML_STATUS_FAILED;
            const int64_t k = dst->src[0]->ne[0], rows = ggml_nrows(dst->src[0]);
            const int64_t padded = (rows + 3) / 4 * 4;
            for (int i = 1; i < 6; ++i) {
                if ((reinterpret_cast<uintptr_t>(dst->src[i]->data) & 15) != 0)
                    return GGML_STATUS_FAILED;
            }
            if (((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(dst->data)) & 15) != 0)
                return GGML_STATUS_FAILED;
            auto* base   = static_cast<char*>(dst->data);
            auto* x_new  = reinterpret_cast<float*>(base);
            auto* dst_q  = reinterpret_cast<int8_t*>(base + size_t(4) * size_t(rows) * size_t(k));
            auto* scales = reinterpret_cast<float*>(dst_q + size_t(padded) * size_t(k));
            if (padded > rows) {
                if (cuda_memset_async(dst_q + size_t(rows) * size_t(k), 0, size_t(padded - rows) * size_t(k), stream) != cuda_success)
                    return GGML_STATUS_FAILED;
            }
            const size_t smem = size_t(k) * sizeof(float);
            auto kernel       = params.tanh_gate ? rms_affine_convrot_h256<true, Input> : rms_affine_convrot_h256<false, Input>;
            if (smem >= (48 << 10) && cuda_set_shared_memory(kernel, int(smem)) != cuda_success)
                return GGML_STATUS_FAILED;
            auto source = [dst](int i) { return static_cast<const float*>(dst->src[i]->data); };
            kernel<<<unsigned(rows), 256, smem, stream>>>(out, source(1), source(2), source(3), source(4), source(5),
                                                          x_new, dst_q, scales, int(k), int(rows), params.eps_post, params.eps_pre, out_scale,
                                                          dst->src[6] ? static_cast<const int32_t*>(dst->src[6]->data) : nullptr);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static ggml_status convrot_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            return convrot_launch(static_cast<CUDAStream>(context.stream), nodes[0], static_cast<const float*>(nodes[0]->src[0]->data), 1.f);
        }
    }

#if defined(SD_CUDA_VENDOR_HIP)
    int rms_modulate_match(const ggml_cgraph* graph, int first) {
        return sd_rms_affine::modulate_match(nullptr, graph, first, nullptr);
    }

    ggml_status rms_modulate_pack(CUDAStream stream, ggml_tensor* const* nodes, void* output, bool fp16) {
        const auto op    = sd_rms_affine::describe(nodes, sd_rms_affine::modulate_nodes);
        const auto error = fp16 ? sd_rms_affine::launch<half, sd_rms_affine::Kind::Modulate>(stream, op, static_cast<half*>(output))
                                : sd_rms_affine::launch<CUDABFloat16, sd_rms_affine::Kind::Modulate>(stream, op, static_cast<CUDABFloat16*>(output));
        return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
#endif

    int rms_affine_match(const ggml_cgraph* graph, int first) {
        return sd_rms_affine::match(nullptr, graph, first, nullptr);
    }

    template <typename T>
    static ggml_status pack_residual(CUDAStream stream, const sd_rms_affine::Operation& op, T* dst) {
        const auto error = op.kind == sd_rms_affine::Kind::SelfResidual
                               ? sd_rms_affine::launch<T, sd_rms_affine::Kind::SelfResidual>(stream, op, dst)
                               : sd_rms_affine::launch<T, sd_rms_affine::Kind::Residual>(stream, op, dst);
        return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    ggml_status rms_affine_pack(CUDAStream stream, ggml_tensor* const* nodes, void* output, ggml_type type) {
        const auto op = sd_rms_affine::describe(nodes, sd_rms_affine::residual_nodes);
#if defined(SD_CUDA_VENDOR_HIP)
        if (type == GGML_TYPE_F16)
            return pack_residual(stream, op, static_cast<half*>(output));
#endif
        GGML_ASSERT(type == GGML_TYPE_BF16);
        return pack_residual(stream, op, static_cast<CUDABFloat16*>(output));
    }

#if !defined(SD_CUDA_VENDOR_HIP) && !defined(SD_CUDA_VENDOR_MUSA)
    ggml_status rms_affine_convrot_half(CUDAStream stream, ggml_tensor* dst, const void* out, float out_scale) {
        return sd_rms_affine::convrot_launch(stream, dst, static_cast<const half*>(out), out_scale);
    }
#endif

    void register_rms_affine(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.rms_affine_residual." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_RMS_NORM;
        desc.priority             = 300;
        desc.match                = sd_rms_affine::match;
        desc.optimize             = sd_rms_affine::optimize;
        desc.prepare              = sd_rms_affine::prepare;
        desc.destroy              = sd_rms_affine::destroy;
        desc.execute              = sd_rms_affine::execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name = "sd.rms_affine_modulate." SD_CUDA_NAME ".v1";
        // Prefer the existing fusion that also produces ConvRot input when available.
        desc.priority = 200;
        desc.match    = sd_rms_affine::modulate_match;
        desc.optimize = nullptr;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));

        ggml_ext_kernel_desc rac = {};
        rac.abi_version          = GGML_EXT_ABI_VERSION;
        rac.name                 = "sd.rms_affine_convrot." SD_CUDA_NAME ".v1";
        rac.op                   = GGML_OP_CUSTOM;
        rac.custom_op            = sd_ggml_rms_affine_convrot_op();
        rac.priority             = 100;
        rac.supports             = sd_rms_affine::convrot_supports;
        rac.execute              = sd_rms_affine::convrot_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &rac, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
