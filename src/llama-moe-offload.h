#pragma once

#include "llama.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <map>
#include <vector>

// MoE offload: keep the most routed experts of each MUL_MAT_ID weight in device memory and the others in host memory that the device reads in place.
// The selection follows the reference tool plan_placement.py: same budget rules, same order (higher count, then lower layer, then lower expert).
// All functions throw std::runtime_error with a message that names the offending input.

// routing counts validated against the MoE layers of the model
struct llama_moe_counts {
    int32_t n_expert = 0;
    std::map<int32_t, std::vector<double>> layers; // layer -> count per expert, experts missing from the input are 0
};

// the layer ids of the input must be exactly moe_layers, expert ids in [0, n_expert), counts >= 0 and finite, no duplicates
llama_moe_counts llama_moe_offload_validate_counts(
        const llama_moe_offload_count * counts, size_t n_counts, const std::vector<int32_t> & moe_layers, int32_t n_expert);

struct llama_moe_budget {
    int64_t                  n_gpu;  // (layer, expert) pairs in device memory, in [0, n_layers * n_expert]
    llama_moe_offload_policy policy; // the per-layer budget forces the per-layer policy
};

// expert_bytes: bytes of one expert in one layer over all placed tensors, used for the GiB budget
llama_moe_budget llama_moe_offload_resolve_budget(
        const llama_moe_offload_params & params, size_t n_layers, int32_t n_expert, uint64_t expert_bytes);

struct llama_moe_placement {
    std::map<int32_t, std::vector<bool>> on_gpu; // layer -> per expert
};

llama_moe_placement llama_moe_offload_select(const llama_moe_counts & counts, const llama_moe_budget & budget);

// byte ranges of one placed tensor
struct llama_moe_runs {
    std::vector<ggml_backend_placed_run> runs; // sorted, contiguous, aligned to gran, cover [0, mapped_size), adjacent runs differ in placement
    size_t  mapped_size     = 0;               // data_size rounded up to gran
    int64_t gpu_bytes_delta = 0;               // device bytes in [0, data_size): effective - requested
    int32_t n_unaligned     = 0;               // boundaries between device and host experts that had to be rounded
};

// on_gpu: placement per expert, slab: bytes per expert, data_size: allocation size of the tensor (>= slab * n_expert, padding goes with the last expert)
// each unaligned boundary is rounded once: GPU_UP gives the page to the device run, GPU_DOWN to the host run
llama_moe_runs llama_moe_offload_align_runs(
        const std::vector<bool> & on_gpu, size_t slab, size_t data_size, size_t gran, llama_moe_offload_rounding rounding);

struct llama_moe_backend_choice {
    ggml_backend_placed_kind kind;
    size_t                   gran;
};

// egm_gran / numa_gran: 0 if the kind is not available on the device
// auto picks numa if available (faster host reads on GH200), else egm if slab is a multiple of egm_gran
llama_moe_backend_choice llama_moe_offload_choose_backend(
        llama_moe_offload_backend backend, size_t slab, size_t egm_gran, size_t numa_gran);

// an expert weight that gets its own placed buffer
struct llama_moe_placed_tensor {
    ggml_tensor *              tensor; // MUL_MAT_ID weight {.., .., n_expert}, not allocated yet
    int32_t                    layer;
    ggml_backend_buffer_type_t buft;   // default buffer type of a device with placed buffer support
};

// selects the placement, allocates each tensor in its own placed buffer and logs the effective placement
std::vector<ggml_backend_buffer_ptr> llama_moe_offload_alloc(
        const llama_moe_offload_params & params, const std::vector<llama_moe_placed_tensor> & tensors, int32_t n_expert);
