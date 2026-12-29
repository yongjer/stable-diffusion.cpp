#ifndef __SD_CORE_CUDA_I8_HALF_PROJECTION_H__
#define __SD_CORE_CUDA_I8_HALF_PROJECTION_H__

#include <climits>
#include <cstdint>
#include "core/cuda/i8_gemm.h"
#include "core/ggml_extensions.h"
#include "int8_common.h"

// An INT8 projection whose only consumer is fused with it. The FP32 activation between two
// kernels costs more than either computation, so the pair exchanges FP16 through the workspace.
namespace SD_CUDA_NAMESPACE::i8 {
    static bool half_projection_describe(const ggml_tensor* mat, SDI8Operation* op) {
        if (!mat || !sd_ggml_i8_describe(mat, op) || mat->view_src || mat->type != GGML_TYPE_F32 || !ggml_is_contiguous(mat) ||
            op->input->type != GGML_TYPE_I8 || !op->packed || op->codebook || op->w4a4 || op->bias || !op->weight_scale)
            return false;
        // Longer rows could overflow the INT32 accumulator.
        if (op->k() > INT_MAX / (INT8_MIN * INT8_MIN))
            return false;
        return aligned(op->input, 16) && aligned(op->weight, 16) && aligned(op->weight_scale, 16);
    }

    static SDI8CudaGemmPlan* half_projection_prepare(ggml_backend_dev_t device, const ggml_tensor* mat, float scale, size_t* workspace) {
        SDI8Operation op;
        if (!half_projection_describe(mat, &op))
            return nullptr;
        return sd_cuda_i8_gemm_prepare(device, ggml_nrows(mat), mat->ne[0], op.k(), SDI8GemmActivation::None, workspace, false, scale);
    }

    static bool half_projection_supported(ggml_backend_dev_t device, const ggml_tensor* mat) {
        size_t workspace = 0;
        auto* plan       = half_projection_prepare(device, mat, 1.f, &workspace);
        sd_cuda_i8_gemm_free(plan);
        return plan != nullptr;
    }

    static ggml_status half_projection_execute(SDI8CudaGemmPlan* plan, const ggml_tensor* mat, void* output, void* scratch, cudaStream_t stream) {
        SDI8Operation op;
        if (!plan || !sd_ggml_i8_describe(mat, &op))
            return GGML_STATUS_FAILED;
        const auto* input    = static_cast<const int8_t*>(op.input->data);
        const int64_t padded = (ggml_nrows(mat) + 3) / 4 * 4;
        return sd_cuda_i8_gemm_execute(plan, input, static_cast<const int8_t*>(op.weight->data), reinterpret_cast<const float*>(input + op.k() * padded),
                                       static_cast<const float*>(op.weight_scale->data), static_cast<float*>(output), scratch, stream);
    }
}

#endif
