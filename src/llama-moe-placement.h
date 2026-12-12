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

    std::vector<layer>  layers; // sorted by il
    int64_t             n_expert = 0;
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

// a byte range of a mapping and the memory that backs it
struct llama_moe_range {
    size_t begin;
    size_t end; // exclusive
    bool   on_device;
};

// a page shared by a device run and a host run goes to the device: every device expert is fully in device memory,
// and the device bytes exceed the request by at most one page per boundary
static constexpr bool LLAMA_MOE_DEVICE_UP = true;

// snaps the boundaries of runs to pages: runs must be sorted, without gaps, start at 0 and end at a multiple of page
// the result covers the same bytes, is sorted, page-aligned, without gaps or empty ranges, and adjacent ranges alternate
// a run shorter than a page can vanish, its bytes then follow the neighbouring run
std::vector<llama_moe_range> llama_moe_page_ranges(const std::vector<llama_moe_range> & runs, size_t page, bool device_up);

// one anonymous mapping whose ranges are bound to the device NUMA node or the host NUMA node before any page is touched,
// then faulted in; the only owner of the memory: the destructor checks the pages once more and unmaps
// Linux only; throws std::runtime_error naming the failed call
class llama_moe_mapping {
public:
    // ranges from llama_moe_page_ranges, covering [0, size)
    llama_moe_mapping(const std::vector<llama_moe_range> & ranges, int device_node, int host_node);
    ~llama_moe_mapping();

    llama_moe_mapping(const llama_moe_mapping &) = delete;
    llama_moe_mapping & operator=(const llama_moe_mapping &) = delete;

    void * addr() const { return data; }
    size_t size() const { return ranges.empty() ? 0 : ranges.back().end; }
    size_t bytes(bool on_device) const;

    // number of pages that are not resident on the node of their range, logged with sample offsets
    size_t verify(const char * when) const;

    static size_t page_size();
    // bytes mapped and not yet unmapped by all mappings of the process
    static size_t live_bytes();

private:
    void * data = nullptr;
    std::vector<llama_moe_range> ranges;
    int device_node;
    int host_node;
};
