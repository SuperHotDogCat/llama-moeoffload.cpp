#pragma once

#include "common.cuh"

#include "ggml-backend.h"

#include <memory>

// one virtual range readable by the device, each run backed by device memory or by host memory (see ggml_backend_placed_kind)
struct ggml_cuda_placed_memory {
    ggml_backend_placed_kind kind;
    int    device; // ggml device id
    void * base   = nullptr;
    size_t size   = 0;
    size_t mapped = 0; // egm: bytes mapped from base

    ggml_cuda_placed_memory(ggml_backend_placed_kind kind, int device) : kind(kind), device(device) {}
    ggml_cuda_placed_memory(const ggml_cuda_placed_memory &) = delete;
    ggml_cuda_placed_memory & operator=(const ggml_cuda_placed_memory &) = delete;
    ~ggml_cuda_placed_memory();
};

// alignment of the run boundaries, 0 if the kind is not available on the device
size_t ggml_cuda_placed_granularity(int device, ggml_backend_placed_kind kind);

// runs must be sorted, contiguous, start at 0 and be aligned to ggml_cuda_placed_granularity
// returns nullptr on failure, the reason is logged
std::unique_ptr<ggml_cuda_placed_memory> ggml_cuda_placed_alloc(int device, ggml_backend_placed_kind kind, const ggml_backend_placed_run * runs, size_t n_runs);
