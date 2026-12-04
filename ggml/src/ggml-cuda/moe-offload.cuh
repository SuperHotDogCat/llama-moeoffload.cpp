#pragma once

#include "ggml-cuda.h"
#include "moe-offload-layout.h"

#include <functional>
#include <string>

#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_MOE_OFFLOAD_SUPPORTED
#endif

struct ggml_cuda_moe_alloc {
    void * ptr       = nullptr;
    size_t size      = 0; // mapped bytes
    size_t gpu_bytes = 0; // bytes of [0, total) in GPU memory
    std::function<void()> release;
    std::string desc;     // backend and reason, for the log
};

// allocate one expert tensor of n_expert slabs (total includes tail padding)
// the current CUDA device must be device; on failure return false and set err
bool ggml_cuda_moe_alloc_tensor(
        int device, int physical_device, ggml_cuda_moe_offload_backend backend, ggml_cuda_moe_offload_rounding rounding,
        const bool * on_gpu, int64_t n_expert, size_t slab, size_t total,
        ggml_cuda_moe_alloc & out, std::string & err);

// GPU bytes the allocation would use, for memory estimates (page rounding, egm not considered)
size_t ggml_cuda_moe_gpu_bytes_estimate(ggml_cuda_moe_offload_rounding rounding, const bool * on_gpu, int64_t n_expert, size_t slab, size_t total);
