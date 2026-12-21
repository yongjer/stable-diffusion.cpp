#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

#ifdef SD_CUDA_VAE_CUTLASS
#include "cutlass/conv/convolution.h"
#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop_with_broadcast.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/layout/tensor.h"
#endif

namespace SD_CUDA_NAMESPACE {
    namespace sd_vae_nhwc {

        static cublasHandle_t vae_blas_handle(ggml_backend_t backend) {
            static std::mutex mutex;
            static std::unordered_map<ggml_backend_t, cublasHandle_t> handles;
            std::lock_guard<std::mutex> lock(mutex);
            auto it = handles.find(backend);
            if (it != handles.end())
                return it->second;
            cublasHandle_t handle = nullptr;
            if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
                return nullptr;
            cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
            handles.emplace(backend, handle);
            return handle;
        }

        // NCHW F32 [W, H, C, N] -> NHWC F16 [C, W, H, N]
        static __global__ void nchw_f32_to_nhwc_f16_kernel(const float* __restrict__ src,
                                                           half* __restrict__ dst,
                                                           int64_t spatial,
                                                           int channels,
                                                           int64_t total) {
            const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            const int c        = int(idx % channels);
            const int64_t rem  = idx / channels;
            const int64_t hw   = rem % spatial;
            const int64_t n    = rem / spatial;
            const float val    = src[(n * channels + c) * spatial + hw];
            dst[idx]           = __float2half_rn(val);
        }

        // NHWC F16 [C_in, W, H, N] -> NCHW F32 [W, H, C_out, N] (slices first C_out channels)
        static __global__ void nhwc_f16_to_nchw_f32_kernel(const half* __restrict__ src,
                                                           float* __restrict__ dst,
                                                           int64_t spatial,
                                                           int c_in,
                                                           int c_out,
                                                           int64_t total) {
            const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            const int64_t hw  = idx % spatial;
            const int64_t rem = idx / spatial;
            const int c       = int(rem % c_out);
            const int64_t n   = rem / c_out;
            dst[idx]          = __half2float(src[(n * spatial + hw) * c_in + c]);
        }

        // Nearest-neighbor 2x upsample in NHWC F16, vectorized 8 halves (float4) per thread.
        static __global__ void upsample2x_nhwc_f16_vec8(const float4* __restrict__ src,
                                                        float4* __restrict__ dst,
                                                        int w_in,
                                                        int h_in,
                                                        int c8,
                                                        int batches) {
            const int w_out    = w_in * 2;
            const int h_out    = h_in * 2;
            const int64_t total = int64_t(batches) * h_out * w_out * c8;
            const int64_t step  = int64_t(gridDim.x) * blockDim.x;
            for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
                const int ci      = int(idx % c8);
                const int64_t pix = idx / c8;
                const int x       = int(pix % w_out);
                const int64_t rem = pix / w_out;
                const int y       = int(rem % h_out);
                const int n       = int(rem / h_out);
                const int64_t in_idx = ((int64_t(n) * h_in + (y >> 1)) * w_in + (x >> 1)) * c8 + ci;
                dst[idx]             = src[in_idx];
            }
        }

        // NHWC FP16 GroupNorm Pass 1: FP32 inner loop (avoids SM89 1/64 FP64 ALU bottleneck),
        // cast per-thread partials to double for exact cross-chunk reduction.
        static __global__ void gn_nhwc_stats_vec4(const uint2* __restrict__ src,
                                                  double* __restrict__ stats,
                                                  int64_t spatial,
                                                  int c4,
                                                  int group_c4,
                                                  int n_groups) {
            const int b         = int(blockIdx.y);
            const int chunk     = int(blockIdx.x);
            const int chunks    = int(gridDim.x);
            const int64_t start = (spatial * chunk) / chunks;
            const int64_t end   = (spatial * (chunk + 1)) / chunks;
            const uint2* base   = src + int64_t(b) * spatial * c4;

            __shared__ double sh_sum[64];
            __shared__ double sh_sq[64];
            if (threadIdx.x < n_groups) {
                sh_sum[threadIdx.x] = 0.0;
                sh_sq[threadIdx.x]  = 0.0;
            }
            __syncthreads();

            const int pix_per_iter = 256 / c4;
            const int ch4          = threadIdx.x % c4;
            const int pix_off      = threadIdx.x / c4;
            const int g            = ch4 / group_c4;

            float sum = 0.0f;
            float sq  = 0.0f;
            for (int64_t p = start + pix_off; p < end; p += pix_per_iter) {
                const uint2 raw = base[p * c4 + ch4];
                const half2 h0  = *reinterpret_cast<const half2*>(&raw.x);
                const half2 h1  = *reinterpret_cast<const half2*>(&raw.y);
                const float x0  = __low2float(h0);
                const float x1  = __high2float(h0);
                const float x2  = __low2float(h1);
                const float x3  = __high2float(h1);
                sum += (x0 + x1) + (x2 + x3);
                sq = __fmaf_rn(x0, x0, sq);
                sq = __fmaf_rn(x1, x1, sq);
                sq = __fmaf_rn(x2, x2, sq);
                sq = __fmaf_rn(x3, x3, sq);
            }

            atomicAdd(&sh_sum[g], double(sum));
            atomicAdd(&sh_sq[g], double(sq));
            __syncthreads();

            if (threadIdx.x < n_groups) {
                const int idx = (b * n_groups + threadIdx.x) * 2;
                atomicAdd(&stats[idx + 0], sh_sum[threadIdx.x]);
                atomicAdd(&stats[idx + 1], sh_sq[threadIdx.x]);
            }
        }

        // NHWC FP16 GroupNorm Pass 2: precompute gain/off per channel in SMEM, apply vectorized 4-half (+ optional SiLU).
        template <bool silu>
        static __global__ void gn_nhwc_apply_vec4(const uint2* __restrict__ src,
                                                  const double* __restrict__ stats,
                                                  const float* __restrict__ weight,
                                                  const float* __restrict__ bias,
                                                  uint2* __restrict__ dst,
                                                  int64_t spatial,
                                                  int channels,
                                                  int group_ch,
                                                  int n_groups,
                                                  double inv_group_size,
                                                  float eps) {
            const int b = int(blockIdx.y);
            __shared__ float sh_gain[512];
            __shared__ float sh_off[512];

            for (int c = threadIdx.x; c < channels; c += blockDim.x) {
                const int g       = b * n_groups + c / group_ch;
                const double mean = stats[g * 2 + 0] * inv_group_size;
                const double var  = fmax(stats[g * 2 + 1] * inv_group_size - mean * mean, 0.0);
                const float inv_s = rsqrtf(float(var) + eps);
                const float gain  = weight[c] * inv_s;
                sh_gain[c]        = gain;
                sh_off[c]         = bias[c] - float(mean) * gain;
            }
            __syncthreads();

            const int c4          = channels >> 2;
            const int64_t total4  = spatial * c4;
            const uint2* s_ptr    = src + int64_t(b) * total4;
            uint2* d_ptr          = dst + int64_t(b) * total4;
            const int64_t step    = int64_t(gridDim.x) * blockDim.x;

            for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total4; i += step) {
                const int c0    = int(i % c4) << 2;
                const uint2 raw = s_ptr[i];
                const half2 h0  = *reinterpret_cast<const half2*>(&raw.x);
                const half2 h1  = *reinterpret_cast<const half2*>(&raw.y);
                float x0        = __fmaf_rn(__low2float(h0), sh_gain[c0 + 0], sh_off[c0 + 0]);
                float x1        = __fmaf_rn(__high2float(h0), sh_gain[c0 + 1], sh_off[c0 + 1]);
                float x2        = __fmaf_rn(__low2float(h1), sh_gain[c0 + 2], sh_off[c0 + 2]);
                float x3        = __fmaf_rn(__high2float(h1), sh_gain[c0 + 3], sh_off[c0 + 3]);
                if constexpr (silu) {
                    x0 = x0 / (1.f + expf(-x0));
                    x1 = x1 / (1.f + expf(-x1));
                    x2 = x2 / (1.f + expf(-x2));
                    x3 = x3 / (1.f + expf(-x3));
                }
                const half2 o0 = __floats2half2_rn(x0, x1);
                const half2 o1 = __floats2half2_rn(x2, x3);
                uint2 out;
                out.x    = *reinterpret_cast<const unsigned int*>(&o0);
                out.y    = *reinterpret_cast<const unsigned int*>(&o1);
                d_ptr[i] = out;
            }
        }

        // Repack Conv2d filter [KW, KH, C_in, C_out] (NCHW) -> [C_out_pad, KH, KW, C_in] (KRSC FP16).
        template <typename SrcT>
        static __global__ void repack_filter_krsc(const SrcT* __restrict__ src,
                                                  half* __restrict__ dst,
                                                  int kw,
                                                  int kh,
                                                  int c_in,
                                                  int c_out_real,
                                                  int c_out_pad) {
            const int64_t total = int64_t(c_out_pad) * kh * kw * c_in;
            const int64_t idx   = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            const int c       = int(idx % c_in);
            int64_t rem       = idx / c_in;
            const int s       = int(rem % kw);
            rem               = rem / kw;
            const int r       = int(rem % kh);
            const int k       = int(rem / kh);
            if (k >= c_out_real) {
                dst[idx] = __float2half_rn(0.0f);
                return;
            }
            const int64_t src_idx = ((int64_t(k) * c_in + c) * kh + r) * kw + s;
            if constexpr (std::is_same<SrcT, half>::value) {
                dst[idx] = src[src_idx];
            } else {
                dst[idx] = __float2half_rn(src[src_idx]);
            }
        }

        // Row-wise scale + softmax (FP32 scores -> FP16 probs) for chunked VAE self-attention.
        static __global__ void scale_softmax_f32_to_f16(const float* __restrict__ scores,
                                                        half* __restrict__ probs,
                                                        int rows,
                                                        int cols,
                                                        float scale) {
            const int row = int(blockIdx.x);
            if (row >= rows)
                return;
            const float* s_row = scores + int64_t(row) * cols;
            half* p_row        = probs + int64_t(row) * cols;

            float local_max = -INFINITY;
            for (int c = threadIdx.x; c < cols; c += blockDim.x) {
                local_max = fmaxf(local_max, s_row[c] * scale);
            }
            __shared__ float smem[32];
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                local_max = fmaxf(local_max, cuda_shuffle_xor(local_max, offset, 32));
            if (lane == 0)
                smem[warp] = local_max;
            __syncthreads();
            if (warp == 0) {
                float m = lane < (blockDim.x / 32) ? smem[lane] : -INFINITY;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    m = fmaxf(m, cuda_shuffle_xor(m, offset, 32));
                if (lane == 0)
                    smem[0] = m;
            }
            __syncthreads();
            const float row_max = smem[0];

            float local_sum = 0.0f;
            for (int c = threadIdx.x; c < cols; c += blockDim.x) {
                local_sum += expf(s_row[c] * scale - row_max);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                local_sum += cuda_shuffle_xor(local_sum, offset, 32);
            if (lane == 0)
                smem[warp] = local_sum;
            __syncthreads();
            if (warp == 0) {
                float s = lane < (blockDim.x / 32) ? smem[lane] : 0.0f;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    s += cuda_shuffle_xor(s, offset, 32);
                if (lane == 0)
                    smem[0] = 1.0f / s;
            }
            __syncthreads();
            const float inv_sum = smem[0];

            for (int c = threadIdx.x; c < cols; c += blockDim.x) {
                p_row[c] = __float2half_rn(expf(s_row[c] * scale - row_max) * inv_sum);
            }
        }

#ifdef SD_CUDA_VAE_CUTLASS
        using CutlassEpilogueOp = cutlass::epilogue::thread::LinearCombinationBiasElementwise<
            cutlass::half_t,
            cutlass::half_t,
            float,
            cutlass::half_t,
            cutlass::half_t,
            8,
            cutlass::epilogue::thread::Identity<float>,
            cutlass::plus<float>,
            false,
            float>;

        using Conv2dFpropKernel128x128 = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
            cutlass::half_t, cutlass::layout::TensorNHWC,
            cutlass::half_t, cutlass::layout::TensorNHWC,
            cutlass::half_t, cutlass::layout::TensorNHWC,
            cutlass::half_t,
            cutlass::arch::OpClassTensorOp,
            cutlass::arch::Sm80,
            cutlass::gemm::GemmShape<128, 128, 32>,
            cutlass::gemm::GemmShape<64, 64, 32>,
            cutlass::gemm::GemmShape<16, 8, 16>,
            CutlassEpilogueOp,
            cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,
            3,
            cutlass::arch::OpMultiplyAdd,
            cutlass::conv::IteratorAlgorithm::kOptimized,
            cutlass::conv::StrideSupport::kUnity,
            8,
            8>::Kernel;

        using Conv2dFprop128x128 = cutlass::conv::device::ImplicitGemmConvolution<Conv2dFpropKernel128x128>;
#endif

        static bool device_supports_sm80(ggml_backend_dev_t device) {
            static std::mutex mutex;
            static std::unordered_map<ggml_backend_dev_t, bool> cache;
            std::lock_guard<std::mutex> lock(mutex);
            auto it = cache.find(device);
            if (it != cache.end())
                return it->second;
            const auto info = cuda_device_info(device);
            bool ok         = false;
            cudaDeviceProp props = {};
            if (info.device >= 0 && cudaGetDeviceProperties(&props, info.device) == cudaSuccess) {
                ok = props.major >= 8;
            }
            cache.emplace(device, ok);
            return ok;
        }

        // ---- 1. sd.vae_nchw_to_nhwc_f16.v1 ----
        static bool to_nhwc_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
            return device_supports_sm80(device) && sd_ggml_vae_nchw_to_nhwc_f16_describe(dst);
        }

        static ggml_status to_nhwc_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            auto* dst = nodes[0];
            if (!cuda_context(execution->backend, &context) || !sd_ggml_vae_nchw_to_nhwc_f16_describe(dst))
                return GGML_STATUS_FAILED;
            const auto* x       = dst->src[0];
            const int64_t total = ggml_nelements(x);
            const int64_t sp    = x->ne[0] * x->ne[1];
            const int ch        = int(x->ne[2]);
            auto stream         = static_cast<CUDAStream>(context.stream);
            nchw_f32_to_nhwc_f16_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
                static_cast<const float*>(x->data), static_cast<half*>(dst->data), sp, ch, total);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        // ---- 2. sd.vae_nhwc_f16_to_nchw_f32.v1 ----
        static bool to_nchw_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
            int32_t out_c = 0;
            return device_supports_sm80(device) && sd_ggml_vae_nhwc_f16_to_nchw_f32_describe(dst, &out_c);
        }

        static ggml_status to_nchw_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            auto* dst     = nodes[0];
            int32_t out_c = 0;
            if (!cuda_context(execution->backend, &context) || !sd_ggml_vae_nhwc_f16_to_nchw_f32_describe(dst, &out_c))
                return GGML_STATUS_FAILED;
            const auto* x       = dst->src[0];
            const int64_t total = ggml_nelements(dst);
            const int64_t sp    = x->ne[1] * x->ne[2];
            const int c_in      = int(x->ne[0]);
            auto stream         = static_cast<CUDAStream>(context.stream);
            nhwc_f16_to_nchw_f32_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
                static_cast<const half*>(x->data), static_cast<float*>(dst->data), sp, c_in, out_c, total);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        // ---- 3. sd.vae_upsample2x_nhwc_f16.v1 ----
        static bool upsample_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
            return device_supports_sm80(device) && sd_ggml_vae_upsample2x_nhwc_f16_describe(dst) &&
                   dst->ne[0] % 8 == 0;
        }

        static ggml_status upsample_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            auto* dst = nodes[0];
            if (!cuda_context(execution->backend, &context) || !sd_ggml_vae_upsample2x_nhwc_f16_describe(dst))
                return GGML_STATUS_FAILED;
            const auto* x   = dst->src[0];
            const int c8    = int(x->ne[0] / 8);
            const int w_in  = int(x->ne[1]);
            const int h_in  = int(x->ne[2]);
            const int batch = int(x->ne[3]);
            const int64_t total = int64_t(batch) * h_in * 2 * w_in * 2 * c8;
            const unsigned grid = unsigned(std::min<int64_t>((total + 255) / 256, 65535));
            auto stream         = static_cast<CUDAStream>(context.stream);
            upsample2x_nhwc_f16_vec8<<<grid, 256, 0, stream>>>(
                static_cast<const float4*>(x->data), static_cast<float4*>(dst->data), w_in, h_in, c8, batch);
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        // ---- 4. sd.vae_gn_nhwc_f16.v1 ----
        static bool gn_nhwc_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
            SDVAEGroupNormParams params;
            if (!device_supports_sm80(device) || !sd_ggml_vae_gn_nhwc_f16_describe(dst, &params))
                return false;
            const int64_t ch = dst->ne[0];
            const int64_t gc = ch / params.n_groups;
            return ch <= 512 && ch % 4 == 0 && (256 % (ch / 4) == 0) && gc >= 4 && gc % 4 == 0 &&
                   params.n_groups <= 64 && dst->ne[3] <= 65535;
        }

        static ggml_status gn_nhwc_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            SDVAEGroupNormParams params;
            if (!sd_ggml_vae_gn_nhwc_f16_describe(nodes[0], &params))
                return GGML_STATUS_FAILED;
            *workspace = size_t(params.n_groups) * size_t(nodes[0]->ne[3]) * 2 * sizeof(double);
            return GGML_STATUS_SUCCESS;
        }

        static void nhwc_destroy(void*, void*) {}

        static ggml_status gn_nhwc_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            auto* dst = nodes[0];
            SDVAEGroupNormParams params;
            if (!cuda_context(execution->backend, &context) || !execution->workspace ||
                !sd_ggml_vae_gn_nhwc_f16_describe(dst, &params))
                return GGML_STATUS_FAILED;
            const auto* x             = dst->src[0];
            const auto* w             = dst->src[1];
            const auto* b             = dst->src[2];
            const int channels        = int(x->ne[0]);
            const int64_t spatial     = x->ne[1] * x->ne[2];
            const int batches         = int(x->ne[3]);
            const int group_ch        = channels / params.n_groups;
            const int c4              = channels / 4;
            const int group_c4        = group_ch / 4;
            const double inv_grp_size = 1.0 / double(spatial * group_ch);
            const size_t stats_bytes  = size_t(params.n_groups) * size_t(batches) * 2 * sizeof(double);
            auto* stats               = static_cast<double*>(ggml_backend_buffer_get_base(execution->workspace));
            auto stream               = static_cast<CUDAStream>(context.stream);

            if (cuda_memset_async(stats, 0, stats_bytes, stream) != cuda_success)
                return GGML_STATUS_FAILED;

            const int chunks = int(std::min<int64_t>(256, std::max<int64_t>(1, (spatial + 255) / 256)));
            gn_nhwc_stats_vec4<<<dim3(unsigned(chunks), unsigned(batches)), 256, 0, stream>>>(
                static_cast<const uint2*>(x->data), stats, spatial, c4, group_c4, params.n_groups);

            const unsigned apply_blocks = unsigned(std::min<int64_t>((spatial * c4 + 255) / 256, 2048));
            if (params.silu) {
                gn_nhwc_apply_vec4<true><<<dim3(apply_blocks, unsigned(batches)), 256, 0, stream>>>(
                    static_cast<const uint2*>(x->data), stats,
                    static_cast<const float*>(w->data), static_cast<const float*>(b->data),
                    static_cast<uint2*>(dst->data), spatial, channels, group_ch, params.n_groups, inv_grp_size, params.eps);
            } else {
                gn_nhwc_apply_vec4<false><<<dim3(apply_blocks, unsigned(batches)), 256, 0, stream>>>(
                    static_cast<const uint2*>(x->data), stats,
                    static_cast<const float*>(w->data), static_cast<const float*>(b->data),
                    static_cast<uint2*>(dst->data), spatial, channels, group_ch, params.n_groups, inv_grp_size, params.eps);
            }
            return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        // ---- 5. sd.vae_conv2d_nhwc_f16.v1 (CUTLASS SM80/SM89 ImplicitGemm + Bias + Residual) ----
        static bool conv2d_nhwc_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
#ifdef SD_CUDA_VAE_CUTLASS
            SDVAEConv2dNHWCParams params;
            if (!device_supports_sm80(device) || !sd_ggml_vae_conv2d_nhwc_f16_describe(dst, &params))
                return false;
            const auto* x = dst->src[0];
            const auto* w = dst->src[1];
            const int N = int(x->ne[3]), H = int(x->ne[2]), W = int(x->ne[1]), C = int(x->ne[0]);
            const int R = int(w->ne[1]), S = int(w->ne[0]), K = params.pad_out_c;
            cutlass::conv::Conv2dProblemSize prob(
                {N, H, W, C}, {K, R, S, C},
                {params.pad_h, params.pad_h, params.pad_w, params.pad_w},
                {1, 1}, {1, 1}, {N, H, W, K},
                cutlass::conv::Mode::kCrossCorrelation, 1);
            typename Conv2dFprop128x128::Arguments args(
                prob,
                {nullptr, cutlass::layout::TensorNHWC::packed({N, H, W, C})},
                {nullptr, cutlass::layout::TensorNHWC::packed({K, R, S, C})},
                {nullptr, cutlass::layout::TensorNHWC::packed({N, H, W, K})},
                {nullptr, cutlass::layout::TensorNHWC::packed({N, H, W, K})},
                {1.0f, 0.0f});
            return Conv2dFprop128x128::can_implement(args) == cutlass::Status::kSuccess;
#else
            GGML_UNUSED(device);
            GGML_UNUSED(dst);
            return false;
#endif
        }

        static ggml_status conv2d_nhwc_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
#ifdef SD_CUDA_VAE_CUTLASS
            SDVAEConv2dNHWCParams params;
            auto* dst = nodes[0];
            if (!sd_ggml_vae_conv2d_nhwc_f16_describe(dst, &params))
                return GGML_STATUS_FAILED;
            const auto* x   = dst->src[0];
            const auto* w   = dst->src[1];
            const size_t C  = size_t(x->ne[0]);
            const size_t R  = size_t(w->ne[1]);
            const size_t S  = size_t(w->ne[0]);
            const size_t K  = size_t(params.pad_out_c);
            const bool need_repack = !(R == 1 && S == 1 && w->type == GGML_TYPE_F16 && int(w->ne[3]) == params.pad_out_c);
            size_t total = 0;
            if (need_repack)
                total += (K * R * S * C * sizeof(half) + 255) / 256 * 256;
            if (int(w->ne[3]) < params.pad_out_c)
                total += (K * sizeof(float) + 255) / 256 * 256;
            *workspace = total;
            return GGML_STATUS_SUCCESS;
#else
            GGML_UNUSED(nodes);
            GGML_UNUSED(workspace);
            return GGML_STATUS_FAILED;
#endif
        }

        static ggml_status conv2d_nhwc_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
#ifdef SD_CUDA_VAE_CUTLASS
            ggml_ext_gpu_context context;
            auto* dst = nodes[0];
            SDVAEConv2dNHWCParams params;
            if (!cuda_context(execution->backend, &context) || !sd_ggml_vae_conv2d_nhwc_f16_describe(dst, &params))
                return GGML_STATUS_FAILED;
            const auto* x        = dst->src[0];
            const auto* w        = dst->src[1];
            const auto* b        = dst->src[2];
            const auto* residual = dst->src[3];
            const int N = int(x->ne[3]), H = int(x->ne[2]), W = int(x->ne[1]), C = int(x->ne[0]);
            const int R = int(w->ne[1]), S = int(w->ne[0]), K_real = int(w->ne[3]), K = params.pad_out_c;
            auto stream = static_cast<cudaStream_t>(context.stream);

            char* scratch = execution->workspace ? static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace)) : nullptr;
            size_t offset = 0;

            const bool need_repack = !(R == 1 && S == 1 && w->type == GGML_TYPE_F16 && K_real == K);
            const cutlass::half_t* filter_ptr = nullptr;
            if (need_repack) {
                auto* repacked      = reinterpret_cast<half*>(scratch + offset);
                const int64_t total = int64_t(K) * R * S * C;
                if (w->type == GGML_TYPE_F16) {
                    repack_filter_krsc<half><<<unsigned((total + 255) / 256), 256, 0, stream>>>(
                        static_cast<const half*>(w->data), repacked, S, R, C, K_real, K);
                } else {
                    repack_filter_krsc<float><<<unsigned((total + 255) / 256), 256, 0, stream>>>(
                        static_cast<const float*>(w->data), repacked, S, R, C, K_real, K);
                }
                filter_ptr = reinterpret_cast<const cutlass::half_t*>(repacked);
                offset += (size_t(total) * sizeof(half) + 255) / 256 * 256;
            } else {
                filter_ptr = static_cast<const cutlass::half_t*>(w->data);
            }

            void* bias_ptr = const_cast<void*>(b->data);
            if (K_real < K) {
                auto* padded_bias = reinterpret_cast<float*>(scratch + offset);
                if (cudaMemsetAsync(padded_bias, 0, size_t(K) * sizeof(float), stream) != cudaSuccess ||
                    cudaMemcpyAsync(padded_bias, b->data, size_t(K_real) * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                    return GGML_STATUS_FAILED;
                bias_ptr = padded_bias;
            }

            cutlass::conv::Conv2dProblemSize prob(
                {N, H, W, C}, {K, R, S, C},
                {params.pad_h, params.pad_h, params.pad_w, params.pad_w},
                {1, 1}, {1, 1}, {N, H, W, K},
                cutlass::conv::Mode::kCrossCorrelation, 1);

            const auto layout_a = cutlass::layout::TensorNHWC::packed({N, H, W, C});
            const auto layout_b = cutlass::layout::TensorNHWC::packed({K, R, S, C});
            const auto layout_d = cutlass::layout::TensorNHWC::packed({N, H, W, K});

            auto* ptr_a = static_cast<cutlass::half_t*>(const_cast<void*>(x->data));
            auto* ptr_b = const_cast<cutlass::half_t*>(filter_ptr);
            auto* ptr_d = static_cast<cutlass::half_t*>(dst->data);
            auto* ptr_c = residual ? static_cast<cutlass::half_t*>(const_cast<void*>(residual->data)) : ptr_d;

            typename Conv2dFprop128x128::Arguments args(
                prob,
                {ptr_a, layout_a},
                {ptr_b, layout_b},
                {ptr_c, layout_d},
                {ptr_d, layout_d},
                {1.0f, residual ? 1.0f : 0.0f},
                cutlass::conv::SplitKMode::kSerial,
                bias_ptr,
                nullptr,
                0,
                0);

            Conv2dFprop128x128 conv_op;
            if (conv_op.initialize(args, nullptr, stream) != cutlass::Status::kSuccess)
                return GGML_STATUS_FAILED;
            if (conv_op.run(stream) != cutlass::Status::kSuccess)
                return GGML_STATUS_FAILED;
            return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
#else
            GGML_UNUSED(execution);
            GGML_UNUSED(nodes);
            return GGML_STATUS_FAILED;
#endif
        }

        // ---- 6. sd.vae_attn_nhwc_f16.v1 (Chunked cuBLAS FP16 TensorCore Attention) ----
        static constexpr int64_t attn_chunk_q = 2048;

        static bool attn_nhwc_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
            return device_supports_sm80(device) && sd_ggml_vae_attn_nhwc_f16_describe(dst);
        }

        static ggml_status attn_nhwc_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
            const auto* dst = nodes[0];
            if (!sd_ggml_vae_attn_nhwc_f16_describe(dst))
                return GGML_STATUS_FAILED;
            const int64_t L  = dst->ne[1] * dst->ne[2];
            const int64_t bq = std::min<int64_t>(L, attn_chunk_q);
            // FP32 scores [bq, L] + FP16 probs [bq, L]
            const size_t s_bytes = (size_t(bq) * size_t(L) * sizeof(float) + 255) / 256 * 256;
            const size_t p_bytes = (size_t(bq) * size_t(L) * sizeof(half) + 255) / 256 * 256;
            *workspace           = s_bytes + p_bytes;
            return GGML_STATUS_SUCCESS;
        }

        static ggml_status attn_nhwc_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            auto* dst = nodes[0];
            if (!cuda_context(execution->backend, &context) || !execution->workspace ||
                !sd_ggml_vae_attn_nhwc_f16_describe(dst))
                return GGML_STATUS_FAILED;
            auto handle = vae_blas_handle(execution->backend);
            if (!handle)
                return GGML_STATUS_FAILED;
            auto stream = static_cast<cudaStream_t>(context.stream);
            if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS)
                return GGML_STATUS_FAILED;

            const auto* q    = dst->src[0];
            const auto* k    = dst->src[1];
            const auto* v    = dst->src[2];
            const int C      = int(q->ne[0]);
            const int64_t L  = q->ne[1] * q->ne[2];
            const int batch  = int(q->ne[3]);
            const int64_t bq = std::min<int64_t>(L, attn_chunk_q);
            const float scale = 1.0f / std::sqrt(float(C));
            const float one   = 1.0f;
            const float zero  = 0.0f;

            auto* scratch        = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
            const size_t s_bytes = (size_t(bq) * size_t(L) * sizeof(float) + 255) / 256 * 256;
            auto* scores         = reinterpret_cast<float*>(scratch);
            auto* probs          = reinterpret_cast<half*>(scratch + s_bytes);

            for (int n = 0; n < batch; ++n) {
                const auto* q_b = static_cast<const half*>(q->data) + int64_t(n) * L * C;
                const auto* k_b = static_cast<const half*>(k->data) + int64_t(n) * L * C;
                const auto* v_b = static_cast<const half*>(v->data) + int64_t(n) * L * C;
                auto* o_b       = static_cast<half*>(dst->data) + int64_t(n) * L * C;

                for (int64_t row0 = 0; row0 < L; row0 += bq) {
                    const int cur_q = int(std::min<int64_t>(bq, L - row0));
                    // Row-major: S[cur_q, L] = Q_chunk[cur_q, C] * K[L, C]^T
                    // Col-major: S^T[L, cur_q] = K^T_cm^T[L, C] * Q_cm[C, cur_q]
                    if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                     int(L), cur_q, C,
                                     &one,
                                     k_b, CUDA_R_16F, C,
                                     q_b + row0 * C, CUDA_R_16F, C,
                                     &zero,
                                     scores, CUDA_R_32F, int(L),
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                        return GGML_STATUS_FAILED;

                    scale_softmax_f32_to_f16<<<unsigned(cur_q), 256, 0, stream>>>(scores, probs, cur_q, int(L), scale);

                    // Row-major: O[cur_q, C] = P[cur_q, L] * V[L, C]
                    // Col-major: O^T[C, cur_q] = V_cm[C, L] * P_cm[L, cur_q]
                    if (cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     C, cur_q, int(L),
                                     &one,
                                     v_b, CUDA_R_16F, C,
                                     probs, CUDA_R_16F, int(L),
                                     &zero,
                                     o_b + row0 * C, CUDA_R_16F, C,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                        return GGML_STATUS_FAILED;
                }
            }
            return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

    }  // namespace sd_vae_nhwc

    void register_vae_nhwc(ggml_backend_dev_t device) {
#ifdef SD_CUDA_VAE_CUTLASS
        if (!sd_vae_nhwc::device_supports_sm80(device))
            return;

        auto reg_op = [&](const char* name, ggml_ext_op_t op,
                          decltype(ggml_ext_kernel_desc::supports) supports,
                          decltype(ggml_ext_kernel_desc::prepare) prepare,
                          decltype(ggml_ext_kernel_desc::execute) execute) {
            ggml_ext_kernel_desc desc = {};
            desc.abi_version          = GGML_EXT_ABI_VERSION;
            desc.name                 = name;
            desc.op                   = GGML_OP_CUSTOM;
            desc.custom_op            = op;
            desc.priority             = 100;
            desc.supports             = supports;
            desc.prepare              = prepare;
            desc.destroy              = prepare ? sd_vae_nhwc::nhwc_destroy : nullptr;
            desc.execute              = execute;
            GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        };

        reg_op("sd.vae_nchw_to_nhwc_f16.cuda.v1", sd_ggml_vae_nchw_to_nhwc_f16_op(),
               sd_vae_nhwc::to_nhwc_supports, nullptr, sd_vae_nhwc::to_nhwc_execute);
        reg_op("sd.vae_nhwc_f16_to_nchw_f32.cuda.v1", sd_ggml_vae_nhwc_f16_to_nchw_f32_op(),
               sd_vae_nhwc::to_nchw_supports, nullptr, sd_vae_nhwc::to_nchw_execute);
        reg_op("sd.vae_upsample2x_nhwc_f16.cuda.v1", sd_ggml_vae_upsample2x_nhwc_f16_op(),
               sd_vae_nhwc::upsample_supports, nullptr, sd_vae_nhwc::upsample_execute);
        reg_op("sd.vae_gn_nhwc_f16.cuda.v1", sd_ggml_vae_gn_nhwc_f16_op(),
               sd_vae_nhwc::gn_nhwc_supports, sd_vae_nhwc::gn_nhwc_prepare, sd_vae_nhwc::gn_nhwc_execute);
        reg_op("sd.vae_conv2d_nhwc_f16.cuda.v1", sd_ggml_vae_conv2d_nhwc_f16_op(),
               sd_vae_nhwc::conv2d_nhwc_supports, sd_vae_nhwc::conv2d_nhwc_prepare, sd_vae_nhwc::conv2d_nhwc_execute);
        reg_op("sd.vae_attn_nhwc_f16.cuda.v1", sd_ggml_vae_attn_nhwc_f16_op(),
               sd_vae_nhwc::attn_nhwc_supports, sd_vae_nhwc::attn_nhwc_prepare, sd_vae_nhwc::attn_nhwc_execute);
#else
        GGML_UNUSED(device);
#endif
    }
}
