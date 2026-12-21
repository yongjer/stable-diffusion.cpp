#include <cstdint>

#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

namespace SD_CUDA_NAMESPACE {
    namespace sd_vae_gn {

        constexpr int gn_threads = 256;

        static __device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v += cuda_shuffle_xor(v, offset, 32);
            return v;
        }

        static __device__ __forceinline__ void atomic_add_f64(double* addr, double val) {
#if defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600)
            atomicAdd(addr, val);
#else
            unsigned long long* ull = reinterpret_cast<unsigned long long*>(addr);
            unsigned long long old  = *ull, assumed;
            do {
                assumed = old;
                old     = atomicCAS(ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
            } while (assumed != old);
#endif
        }

        // Single-pass double-precision sum and sum-of-squares over contiguous [spatial4, group_channels].
        static __global__ void gn_stats_vec4(const float4* __restrict__ src,
                                             double* __restrict__ stats,
                                             int64_t group_vec4) {
            const int group_idx = int(blockIdx.y);
            const int chunk_idx = int(blockIdx.x);
            const int chunks    = int(gridDim.x);
            const int64_t start = (group_vec4 * chunk_idx) / chunks;
            const int64_t end   = (group_vec4 * (chunk_idx + 1)) / chunks;
            const float4* base  = src + int64_t(group_idx) * group_vec4;

            double sum = 0.0;
            double sq  = 0.0;
            for (int64_t i = start + threadIdx.x; i < end; i += gn_threads) {
                const float4 v = base[i];
                const double x = v.x, y = v.y, z = v.z, w = v.w;
                sum += (x + y) + (z + w);
                sq += (x * x + y * y) + (z * z + w * w);
            }

            __shared__ double sh_sum[gn_threads / 32];
            __shared__ double sh_sq[gn_threads / 32];
            sum            = warp_sum_f64(sum);
            sq             = warp_sum_f64(sq);
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            if (lane == 0) {
                sh_sum[warp] = sum;
                sh_sq[warp]  = sq;
            }
            __syncthreads();
            if (warp == 0) {
                sum = lane < (gn_threads / 32) ? sh_sum[lane] : 0.0;
                sq  = lane < (gn_threads / 32) ? sh_sq[lane] : 0.0;
                sum = warp_sum_f64(sum);
                sq  = warp_sum_f64(sq);
                if (lane == 0) {
                    atomic_add_f64(&stats[group_idx * 2 + 0], sum);
                    atomic_add_f64(&stats[group_idx * 2 + 1], sq);
                }
            }
        }

        template <bool silu>
        static __global__ void gn_apply_vec4(const float4* __restrict__ src,
                                             const double* __restrict__ stats,
                                             const float* __restrict__ weight,
                                             const float* __restrict__ bias,
                                             float4* __restrict__ dst,
                                             int64_t spatial4,
                                             int channels,
                                             int group_channels,
                                             int n_groups,
                                             double inv_group_size,
                                             float eps) {
            const int ch_batch  = int(blockIdx.y);
            const int c         = ch_batch % channels;
            const int b         = ch_batch / channels;
            const int group_idx = b * n_groups + c / group_channels;

            const double mean = stats[group_idx * 2 + 0] * inv_group_size;
            const double var  = fmax(stats[group_idx * 2 + 1] * inv_group_size - mean * mean, 0.0);
            const float inv_s = rsqrtf(float(var) + eps);
            const float gain  = weight[c] * inv_s;
            const float off   = bias[c] - float(mean) * gain;

            const float4* s_ptr = src + int64_t(ch_batch) * spatial4;
            float4* d_ptr       = dst + int64_t(ch_batch) * spatial4;
            const int64_t step  = int64_t(gridDim.x) * gn_threads;

            for (int64_t i = int64_t(blockIdx.x) * gn_threads + threadIdx.x; i < spatial4; i += step) {
                const float4 v = s_ptr[i];
                float x        = __fmaf_rn(v.x, gain, off);
                float y        = __fmaf_rn(v.y, gain, off);
                float z        = __fmaf_rn(v.z, gain, off);
                float w        = __fmaf_rn(v.w, gain, off);
                if constexpr (silu) {
                    x = x / (1.f + expf(-x));
                    y = y / (1.f + expf(-y));
                    z = z / (1.f + expf(-z));
                    w = w / (1.f + expf(-w));
                }
                d_ptr[i] = make_float4(x, y, z, w);
            }
        }

        static bool gn_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
            SDVAEGroupNormParams params;
            if (!sd_ggml_vae_group_norm_describe(dst, &params))
                return false;
            const int64_t spatial  = dst->ne[0] * dst->ne[1];
            const int64_t channels = dst->ne[2];
            const int64_t batches  = dst->ne[3];
            return spatial >= 4 && spatial % 4 == 0 && batches > 0 &&
                   int64_t(params.n_groups) * batches <= 65535 && channels * batches <= 65535;
        }

        static ggml_status gn_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            SDVAEGroupNormParams params;
            if (!sd_ggml_vae_group_norm_describe(nodes[0], &params))
                return GGML_STATUS_FAILED;
            *workspace = size_t(params.n_groups) * size_t(nodes[0]->ne[3]) * 2 * sizeof(double);
            return GGML_STATUS_SUCCESS;
        }

        static void gn_destroy(void*, void*) {}

        static ggml_status gn_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            auto* dst = nodes[0];
            SDVAEGroupNormParams params;
            if (!cuda_context(execution->backend, &context) || !execution->workspace ||
                !sd_ggml_vae_group_norm_describe(dst, &params))
                return GGML_STATUS_FAILED;

            const auto* x = dst->src[0];
            const auto* w = dst->src[1];
            const auto* b = dst->src[2];
            if ((reinterpret_cast<uintptr_t>(x->data) % 16) != 0 || (reinterpret_cast<uintptr_t>(dst->data) % 16) != 0)
                return GGML_STATUS_FAILED;

            const int64_t spatial4      = (x->ne[0] * x->ne[1]) / 4;
            const int channels          = int(x->ne[2]);
            const int batches           = int(x->ne[3]);
            const int group_channels    = channels / params.n_groups;
            const int64_t group_vec4    = spatial4 * group_channels;
            const double inv_group_size = 1.0 / double(group_vec4 * 4);
            const size_t stats_bytes    = size_t(params.n_groups) * size_t(batches) * 2 * sizeof(double);
            auto* stats                 = static_cast<double*>(ggml_backend_buffer_get_base(execution->workspace));
            auto stream                 = static_cast<CUDAStream>(context.stream);

            if (cuda_memset_async(stats, 0, stats_bytes, stream) != cuda_success)
                return GGML_STATUS_FAILED;

            const int chunks = int(group_vec4 < 4096 ? 1 : (group_vec4 < 65536 ? 4 : 16));
            gn_stats_vec4<<<dim3(unsigned(chunks), unsigned(params.n_groups * batches)), gn_threads, 0, stream>>>(
                static_cast<const float4*>(x->data), stats, group_vec4);

            const unsigned blocks_per_ch = unsigned(spatial4 / gn_threads > 256 ? 256 : (spatial4 + gn_threads - 1) / gn_threads);
            const dim3 apply_grid(blocks_per_ch, unsigned(channels * batches));
            if (params.silu) {
                gn_apply_vec4<true><<<apply_grid, gn_threads, 0, stream>>>(
                    static_cast<const float4*>(x->data), stats,
                    static_cast<const float*>(w->data), static_cast<const float*>(b->data),
                    static_cast<float4*>(dst->data), spatial4, channels, group_channels, params.n_groups, inv_group_size, params.eps);
            } else {
                gn_apply_vec4<false><<<apply_grid, gn_threads, 0, stream>>>(
                    static_cast<const float4*>(x->data), stats,
                    static_cast<const float*>(w->data), static_cast<const float*>(b->data),
                    static_cast<float4*>(dst->data), spatial4, channels, group_channels, params.n_groups, inv_group_size, params.eps);
            }
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
    }

    void register_vae_group_norm(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.vae_group_norm." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_vae_group_norm_op();
        desc.priority             = 100;
        desc.supports             = sd_vae_gn::gn_supports;
        desc.prepare              = sd_vae_gn::gn_prepare;
        desc.destroy              = sd_vae_gn::gn_destroy;
        desc.execute              = sd_vae_gn::gn_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
