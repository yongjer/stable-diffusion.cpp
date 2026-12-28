#ifndef __SD_CORE_CUDA_RMS_AFFINE_H__
#define __SD_CORE_CUDA_RMS_AFFINE_H__

#include "runtime.h"

namespace SD_CUDA_NAMESPACE {
    namespace sd_rms_affine {
        constexpr int modulate_nodes = 3;
        constexpr int residual_nodes = 4;
    }

#if defined(SD_CUDA_VENDOR_HIP)
    int rms_modulate_match(const ggml_cgraph* graph, int first);
    ggml_status rms_modulate_pack(CUDAStream stream, ggml_tensor* const* nodes, void* output, bool fp16);
#endif
    int rms_affine_match(const ggml_cgraph* graph, int first);
    ggml_status rms_affine_pack(CUDAStream stream, ggml_tensor* const* nodes, void* output, ggml_type type);
#if !defined(SD_CUDA_VENDOR_HIP) && !defined(SD_CUDA_VENDOR_MUSA)
    // Runs an RMS affine + ConvRot node with FP16 values * out_scale replacing its first input.
    ggml_status rms_affine_convrot_half(CUDAStream stream, ggml_tensor* dst, const void* out, float out_scale);
#endif
}

#endif
