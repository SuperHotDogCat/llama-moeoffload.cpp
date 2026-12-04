#pragma once

#include "llama.h"
#include "llama-arch.h"

#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct llama_hparams;

// select the GPU experts from routing counts (same algorithm as plan_placement.py)
// counts[i][e]: count of expert e in the i-th layer, layers sorted by id
// global: top n_gpu (layer, expert) pairs by count; per_layer: top n_gpu / n_layers experts in each layer
// ties: higher count, then lower layer, then lower expert
std::vector<std::vector<bool>> llama_moe_offload_select(const std::vector<std::vector<double>> & counts, int64_t n_gpu, bool per_layer);

// number of (layer, expert) pairs in GPU memory for the budget in params; sets per_layer if the per-layer policy is used
int64_t llama_moe_offload_n_gpu(const llama_moe_offload_params & params, int64_t n_layers, size_t expert_bytes, bool & per_layer);

// placement of the MoE expert weights of one model
struct llama_moe_offload {
    explicit llama_moe_offload(const llama_moe_offload_params & params);
    ~llama_moe_offload();

    // loader hook: swap the default CUDA buffer type of expert weights for the MoE offload buffer type
    ggml_backend_buffer_type_t on_tensor(llm_tensor tensor, int bid, const ggml_tensor * t_meta, ggml_backend_buffer_type_t buft);

    // compute the placement once all tensors are created, before buffers are allocated
    void plan(const llama_hparams & hparams, bool verbose);

    // fill on_gpu for an expert weight; false for other tensors
    bool placement(const ggml_tensor * tensor, bool * on_gpu) const;

private:
    struct layer_info {
        int64_t n_expert     = 0;
        size_t  expert_bytes = 0; // bytes of one expert summed over the placed tensors of the layer
        bool    on_cuda      = false;
        bool    off_cuda     = false;
    };

    llama_moe_offload_params params; // pointers below are owned copies
    std::string placement_out;
    std::string counts_source;

    std::map<int32_t, std::vector<double>> counts; // from the counts file
    int32_t n_experts_file = 0;

    std::map<int32_t, layer_info>  layers;
    std::map<std::string, int32_t> tensor_layer;

    std::map<ggml_backend_dev_t, ggml_backend_buffer_type_t> bufts;
    std::map<ggml_backend_dev_t, ggml_backend_cuda_moe_offload_buft_free_t> buft_free;
    bool warned_unsupported = false;

    std::map<int32_t, std::vector<bool>> on_gpu;
    bool planned = false;
};
