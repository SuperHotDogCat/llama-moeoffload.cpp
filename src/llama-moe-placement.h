#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// MoE offload: which experts of the MoE layers stay in device memory, chosen once at load time from routing counts
// the rest stay in host memory that the device reads in place, see llama_model_params::moe_offload_counts

// a MoE layer of the model
struct llama_moe_placement_layer {
    int32_t il;           // absolute layer index
    int32_t device;       // the device that computes the layer, or -1 if its experts are not placed (e.g. CPU layers, tensor overrides)
    size_t  expert_bytes; // bytes of one expert over all the expert tensors of the layer
};

struct llama_moe_placement {
    struct layer {
        int32_t           il;
        int32_t           device;
        size_t            expert_bytes;
        std::vector<bool> on_device;    // [n_expert] for placed layers, empty otherwise
        double            count_device; // routed tokens served by the experts in device memory
        double            count_total;
    };

    std::vector<layer> layers; // sorted by il
    int64_t            n_expert = 0;
    std::vector<size_t> budgets; // device memory for the experts of each device

    // nullptr if il is not a placed layer
    const layer * find_placed(int32_t il) const;
};

// checks the counts against the MoE layers of the model and selects the experts in device memory
// budget is shared among the devices in proportion to the expert bytes of their placed layers
// global: the (layer, expert) pairs with the highest counts, as long as they fit; per-layer: the same number of experts in each layer
// ties go to the lower layer, then to the lower expert; experts without counts have a count of 0
// throws std::runtime_error that names the offending layer or expert if the counts do not match the model
llama_moe_placement llama_moe_placement_select(
        const std::vector<llama_moe_placement_layer> & layers, int64_t n_expert,
        const llama_moe_expert_count * counts, size_t n_counts,
        size_t budget, llama_moe_offload_policy policy);

// logs the placement per layer and the share of the routed tokens served from device memory
void llama_moe_placement_print(const llama_moe_placement & placement, llama_moe_offload_policy policy);
