#pragma once

#include "common.cuh"

#include <functional>

// device is the physical CUDA device; the caller sets it as the current device
bool ggml_cuda_placed_query(int device, ggml_cuda_placed_info * info);

// on success, ptr is the base of the range, host_access is true if the CPU can read and write the range directly,
// and release frees the range
bool ggml_cuda_placed_alloc(int device, ggml_cuda_placed_backend backend, size_t size, int n_runs, const size_t * run_begin, const bool * run_gpu,
        void ** ptr, bool * host_access, std::function<void()> * release);
