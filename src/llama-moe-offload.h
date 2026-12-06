#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

// MoE offload placement: which experts stay in device memory, and the byte ranges that follow from it
// pure functions without I/O, see llama_model_base::load_tensors for the use

// routing count of each expert, for each MoE layer: layer -> [n_expert]
using llama_moe_offload_counts = std::map<int32_t, std::vector<double>>;

// experts in device memory, for each placed layer: layer -> [n_expert]
using llama_moe_offload_placement = std::map<int32_t, std::vector<bool>>;

// checks the counts against the model and returns a count for every expert of every MoE layer (0 if missing)
// throws std::runtime_error naming the bad entry: layer that is not a MoE layer, expert >= n_expert, bad count, duplicate
llama_moe_offload_counts llama_moe_offload_parse_counts(
        const llama_moe_offload_count * counts, size_t n_counts, const std::vector<int32_t> & moe_layers, int64_t n_expert);

// a MoE layer with experts in a placed buffer of device dev
struct llama_moe_offload_layer {
    int32_t il;
    int32_t dev;
    size_t  expert_size; // bytes of one expert over all placed expert tensors of the layer
};

// selects the experts in device memory, independently for each device, like moe_offload/plan_placement.py:
// pairs ranked by count (desc), then layer (asc), then expert (asc); a byte budget takes pairs in rank order while they fit
// throws std::runtime_error if the budget is invalid
llama_moe_offload_placement llama_moe_offload_select(
        const llama_moe_offload_counts & counts, const std::vector<llama_moe_offload_layer> & layers, const llama_moe_offload_params & params);

// byte ranges of a tensor with experts of expert_size bytes, from the expert placement
// covers [0, alloc_size rounded up to granularity); alloc_size beyond the experts (padding) follows the last expert
// a granule shared by a device and a host expert is assigned by rounding; the result is aligned, sorted, contiguous and merged
std::vector<ggml_backend_placed_range> llama_moe_offload_ranges(
        const std::vector<bool> & on_device, size_t expert_size, size_t alloc_size, size_t granularity, llama_moe_offload_rounding rounding);

// device bytes of the ranges within [0, limit)
size_t llama_moe_offload_device_bytes(const std::vector<ggml_backend_placed_range> & ranges, size_t limit);
