#include <cstdint>

#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"

namespace SD_CUDA_NAMESPACE {

    constexpr int channel_norm_threads = 256;

    template <int VEC>
    static __device__ __forceinline__ void channel_norm_load(const float* src, float (&values)[VEC]) {
        if constexpr (VEC == 4) {
            const float4 v = *reinterpret_cast<const float4*>(src);
            values[0]      = v.x;
            values[1]      = v.y;
            values[2]      = v.z;
            values[3]      = v.w;
        } else {
            values[0] = src[0];
        }
    }

    template <int VEC>
    static __device__ __forceinline__ void channel_norm_store(float* dst, const float (&values)[VEC]) {
        if constexpr (VEC == 4) {
            *reinterpret_cast<float4*>(dst) = make_float4(values[0], values[1], values[2], values[3]);
        } else {
            dst[0] = values[0];
        }
    }

    // Each batch is [spatial, channels] with channels outermost, so every thread walks its own
    // positions across all channels with coalesced loads instead of transposing the tensor.
    template <int VEC, bool silu>
    static __global__ void vae_channel_rms_norm(const float* src, const float* gamma, float* dst, int64_t spatial, int channels, float eps) {
        const int64_t position = (int64_t(blockIdx.x) * channel_norm_threads + threadIdx.x) * VEC;
        if (position >= spatial)
            return;
        const int64_t offset = int64_t(blockIdx.y) * channels * spatial + position;
        src += offset;
        dst += offset;

        float sums[VEC] = {};
        for (int channel = 0; channel < channels; ++channel) {
            float values[VEC];
            channel_norm_load<VEC>(src + channel * spatial, values);
#pragma unroll
            for (int i = 0; i < VEC; ++i)
                sums[i] += values[i] * values[i];
        }
        float scales[VEC];
#pragma unroll
        for (int i = 0; i < VEC; ++i)
            scales[i] = rsqrtf(sums[i] / channels + eps);

        for (int channel = 0; channel < channels; ++channel) {
            const float gain = gamma[channel];
            float values[VEC];
            channel_norm_load<VEC>(src + channel * spatial, values);
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float value = __fmul_rn(__fmul_rn(values[i], scales[i]), gain);
                values[i]         = silu ? value / (1.f + expf(-value)) : value;
            }
            channel_norm_store<VEC>(dst + channel * spatial, values);
        }
    }

    static bool channel_norm_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
        SDVAEChannelRMSNormParams params;
        if (!sd_ggml_vae_channel_rms_norm_describe(dst, &params))
            return false;
        const int64_t channels = ggml_nelements(dst->src[1]);
        return channels <= INT32_MAX && dst->ne[3] / channels <= 65535;
    }

    template <int VEC>
    static void launch_channel_norm(const ggml_tensor* dst, bool silu, int64_t spatial, int channels, int64_t batches, float eps, CUDAStream stream) {
        const dim3 grid(unsigned((spatial + int64_t(channel_norm_threads) * VEC - 1) / (int64_t(channel_norm_threads) * VEC)), unsigned(batches));
        const auto* src   = static_cast<const float*>(dst->src[0]->data);
        const auto* gamma = static_cast<const float*>(dst->src[1]->data);
        auto* out         = static_cast<float*>(dst->data);
        if (silu)
            vae_channel_rms_norm<VEC, true><<<grid, channel_norm_threads, 0, stream>>>(src, gamma, out, spatial, channels, eps);
        else
            vae_channel_rms_norm<VEC, false><<<grid, channel_norm_threads, 0, stream>>>(src, gamma, out, spatial, channels, eps);
    }

    static ggml_status channel_norm_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
        ggml_ext_gpu_context context;
        auto* dst = nodes[0];
        SDVAEChannelRMSNormParams params;
        if (!cuda_context(execution->backend, &context) || !sd_ggml_vae_channel_rms_norm_describe(dst, &params))
            return GGML_STATUS_FAILED;

        const int64_t channels = ggml_nelements(dst->src[1]);
        const int64_t spatial  = dst->ne[0] * dst->ne[1] * dst->ne[2];
        const int64_t batches  = dst->ne[3] / channels;
        const auto stream      = static_cast<CUDAStream>(context.stream);
        const bool aligned     = spatial % 4 == 0 && reinterpret_cast<uintptr_t>(dst->src[0]->data) % 16 == 0 &&
                             reinterpret_cast<uintptr_t>(dst->data) % 16 == 0;
        if (aligned)
            launch_channel_norm<4>(dst, params.silu != 0, spatial, int(channels), batches, params.eps, stream);
        else
            launch_channel_norm<1>(dst, params.silu != 0, spatial, int(channels), batches, params.eps, stream);
        return cuda_last_error() == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    void register_vae_channel_norm(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.vae_channel_rms_norm." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_vae_channel_rms_norm_op();
        desc.priority             = 100;
        desc.supports             = channel_norm_supports;
        desc.execute              = channel_norm_execute;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
    }
}
