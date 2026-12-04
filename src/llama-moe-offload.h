#pragma once

#include "llama.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

// MoE expert offload: at load time, keep the most routed experts of each GPU layer in device memory and the others in host memory,
// in one virtual range per expert tensor, so that the CUDA kernels read the host experts directly over NVLink-C2C

// layer -> routing count of each expert
using llama_moe_offload_counts_t = std::map<int32_t, std::vector<double>>;

// layer -> true for the experts in device memory
using llama_moe_offload_selection_t = std::map<int32_t, std::vector<bool>>;

// a byte range of an expert tensor and its placement
struct llama_moe_offload_run {
    size_t begin;
    size_t end;
    bool   gpu;
};

// dense counts for the given layers, checks the layer and expert ids; throws std::runtime_error
LLAMA_API llama_moe_offload_counts_t llama_moe_offload_make_counts(
        const llama_moe_offload_count * counts, size_t n_counts, const std::vector<int32_t> & moe_layers, int32_t n_expert);

// number of (layer, expert) pairs in device memory; a per-layer budget sets policy to per-layer; throws std::runtime_error
LLAMA_API int64_t llama_moe_offload_resolve_n_gpu(
        int32_t gpu_experts, int32_t gpu_experts_per_layer, double gpu_budget_gib, size_t expert_bytes,
        int64_t n_layer, int64_t n_expert, llama_moe_offload_policy & policy);

// same algorithm as moe_offload/plan_placement.py:
// global: the n_gpu pairs with the highest count, ties broken by lower layer then lower expert
// per-layer: the n_gpu / n_layer experts with the highest count in each layer, ties broken by lower expert
LLAMA_API llama_moe_offload_selection_t llama_moe_offload_select(
        const llama_moe_offload_counts_t & counts, int64_t n_gpu, llama_moe_offload_policy policy);

// maximal runs of experts with the same placement, as byte ranges of slab bytes per expert
LLAMA_API std::vector<llama_moe_offload_run> llama_moe_offload_expert_runs(const std::vector<bool> & gpu, size_t slab);

// snaps each boundary between runs to a multiple of gran with one rule, the last run ends at total
// gpu-up moves a straddling page to the GPU run, gpu-down to the CPU run; runs that become empty are dropped and equal neighbours merged
// the result is contiguous, not overlapping, aligned to gran, and covers [0, total)
LLAMA_API std::vector<llama_moe_offload_run> llama_moe_offload_align_runs(
        const std::vector<llama_moe_offload_run> & runs, size_t total, size_t gran, llama_moe_offload_rounding rounding);

// backend of one expert tensor with slab bytes per expert; auto: numa if available, else egm (with rounded runs if slab is not a multiple of its granularity)
// reason explains the choice; throws std::runtime_error if none is usable
LLAMA_API llama_moe_offload_backend llama_moe_offload_choose_backend(
        llama_moe_offload_backend requested, size_t slab, const ggml_cuda_placed_info & info, std::string & reason);

// allocates the expert tensors of the CUDA contexts in placed buffers, before the other tensors of the contexts are allocated
// ctxs are all the weight contexts of the model with their buffer types
// returns the placed buffers of each context; nothing if offload is disabled
LLAMA_API std::map<ggml_context *, std::vector<ggml_backend_buffer_ptr>> llama_moe_offload_apply(
        const llama_model_params & params, const std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context *>> & ctxs, bool no_alloc);
