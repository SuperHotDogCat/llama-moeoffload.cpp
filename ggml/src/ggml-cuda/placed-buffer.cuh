#pragma once

#include "ggml-backend.h"

// placed buffer type, see ggml_backend_placed_buffer_type_new_t in ggml-backend.h
// device is the ggml device index, physical_device the CUDA device that backs it

ggml_backend_buffer_type_t ggml_cuda_placed_buffer_type_new(int device, int physical_device, ggml_backend_dev_t dev, enum ggml_backend_placed_kind kind);

void ggml_cuda_placed_buffer_type_free(ggml_backend_buffer_type_t buft);

void ggml_cuda_placed_buffer_type_set_ranges(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor,
        const struct ggml_backend_placed_range * ranges, size_t n_ranges);

bool ggml_backend_buft_is_cuda_placed(ggml_backend_buffer_type_t buft);
