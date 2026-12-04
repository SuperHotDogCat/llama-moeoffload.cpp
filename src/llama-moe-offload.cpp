#include "llama-moe-offload.h"

#include "llama-hparams.h"
#include "llama-impl.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <tuple>

std::vector<std::vector<bool>> llama_moe_offload_select(const std::vector<std::vector<double>> & counts, int64_t n_gpu, bool per_layer) {
    const int64_t n_layers = (int64_t) counts.size();
    const int64_t n_expert = n_layers > 0 ? (int64_t) counts[0].size() : 0;

    std::vector<std::vector<bool>> res(n_layers, std::vector<bool>(n_expert, false));
    n_gpu = std::max<int64_t>(0, std::min<int64_t>(n_gpu, n_layers * n_expert));

    if (!per_layer) {
        std::vector<std::tuple<double, int64_t, int64_t>> pairs;
        pairs.reserve(n_layers * n_expert);
        for (int64_t il = 0; il < n_layers; ++il) {
            for (int64_t e = 0; e < n_expert; ++e) {
                pairs.emplace_back(counts[il][e], il, e);
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const auto & a, const auto & b) {
            if (std::get<0>(a) != std::get<0>(b)) {
                return std::get<0>(a) > std::get<0>(b);
            }
            return std::make_pair(std::get<1>(a), std::get<2>(a)) < std::make_pair(std::get<1>(b), std::get<2>(b));
        });
        for (int64_t i = 0; i < n_gpu; ++i) {
            res[std::get<1>(pairs[i])][std::get<2>(pairs[i])] = true;
        }
    } else if (n_layers > 0) {
        const int64_t k = n_gpu / n_layers;
        for (int64_t il = 0; il < n_layers; ++il) {
            std::vector<int64_t> ranked(n_expert);
            std::iota(ranked.begin(), ranked.end(), 0);
            std::sort(ranked.begin(), ranked.end(), [&](int64_t a, int64_t b) {
                if (counts[il][a] != counts[il][b]) {
                    return counts[il][a] > counts[il][b];
                }
                return a < b;
            });
            for (int64_t i = 0; i < k; ++i) {
                res[il][ranked[i]] = true;
            }
        }
    }
    return res;
}

int64_t llama_moe_offload_n_gpu(const llama_moe_offload_params & params, int64_t n_layers, size_t expert_bytes, bool & per_layer) {
    per_layer = params.policy == LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER;
    const int n_set = (params.gpu_experts >= 0) + (params.gpu_experts_per_layer >= 0) + (params.gpu_budget_gib >= 0.0);
    if (n_set != 1) {
        throw std::runtime_error("MoE offload: set exactly one of gpu_experts, gpu_experts_per_layer and gpu_budget_gib");
    }
    if (params.gpu_experts_per_layer >= 0) {
        per_layer = true;
        return (int64_t) params.gpu_experts_per_layer * n_layers;
    }
    if (params.gpu_experts >= 0) {
        return params.gpu_experts;
    }
    if (expert_bytes == 0) {
        throw std::runtime_error("MoE offload: expert size is 0");
    }
    return (int64_t) std::floor(params.gpu_budget_gib * 1073741824.0 / (double) expert_bytes);
}

static bool llama_moe_offload_placement_cb(const ggml_tensor * tensor, bool * on_gpu, void * user_data) {
    return ((const llama_moe_offload *) user_data)->placement(tensor, on_gpu);
}

llama_moe_offload::llama_moe_offload(const llama_moe_offload_params & p) : params(p) {
    if (p.n_layers <= 0 || p.n_experts <= 0 || p.layer_ids == nullptr || p.counts == nullptr) {
        throw std::runtime_error("MoE offload: the routing counts are empty");
    }
    for (int32_t i = 0; i < p.n_layers; ++i) {
        const int32_t il = p.layer_ids[i];
        if (counts.count(il)) {
            throw std::runtime_error(format("MoE offload: layer %d appears twice in the routing counts", il));
        }
        std::vector<double> row(p.counts + (size_t) i * p.n_experts, p.counts + (size_t) (i + 1) * p.n_experts);
        for (int32_t e = 0; e < p.n_experts; ++e) {
            if (!(row[e] >= 0.0)) {
                throw std::runtime_error(format("MoE offload: layer %d, expert %d: count must be a non-negative number", il, e));
            }
        }
        counts.emplace(il, std::move(row));
    }
    n_experts_file = p.n_experts;
    placement_out  = p.placement_out ? p.placement_out : "";
    counts_source  = p.counts_source ? p.counts_source : "";
    params.layer_ids     = nullptr;
    params.counts        = nullptr;
    params.placement_out = nullptr;
    params.counts_source = nullptr;
}

llama_moe_offload::~llama_moe_offload() {
    for (auto & [dev, buft] : bufts) {
        buft_free.at(dev)(buft);
    }
}

ggml_backend_buffer_type_t llama_moe_offload::on_tensor(llm_tensor tensor, int bid, const ggml_tensor * t_meta, ggml_backend_buffer_type_t buft) {
    if (tensor != LLM_TENSOR_FFN_GATE_EXPS && tensor != LLM_TENSOR_FFN_UP_EXPS &&
        tensor != LLM_TENSOR_FFN_DOWN_EXPS && tensor != LLM_TENSOR_FFN_GATE_UP_EXPS) {
        return buft;
    }
    if (bid < 0 || t_meta->ne[2] <= 1 || t_meta->ne[3] != 1) {
        return buft;
    }

    layer_info & li = layers[bid];
    if (li.n_expert != 0 && li.n_expert != t_meta->ne[2]) {
        throw std::runtime_error(format("MoE offload: %s has %" PRId64 " experts, other expert tensors of layer %d have %" PRId64,
            t_meta->name, t_meta->ne[2], bid, li.n_expert));
    }
    li.n_expert      = t_meta->ne[2];
    li.expert_bytes += ggml_nbytes(t_meta) / t_meta->ne[2];
    tensor_layer[t_meta->name] = bid;

    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || buft != ggml_backend_dev_buffer_type(dev) || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        li.off_cuda = true;
        return buft;
    }

    auto it = bufts.find(dev);
    if (it == bufts.end()) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fn_new  = (ggml_backend_cuda_moe_offload_buft_new_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_offload_buft_new");
        auto fn_free = (ggml_backend_cuda_moe_offload_buft_free_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_offload_buft_free");
        if (fn_new == nullptr || fn_free == nullptr) {
            if (!warned_unsupported) {
                LLAMA_LOG_WARN("%s: device %s does not support MoE offload, its experts stay in its memory\n", __func__, ggml_backend_dev_name(dev));
                warned_unsupported = true;
            }
            li.off_cuda = true;
            return buft;
        }

        ggml_cuda_moe_offload_params cp = {};
        cp.backend   = (ggml_cuda_moe_offload_backend)  params.backend;
        cp.rounding  = (ggml_cuda_moe_offload_rounding) params.rounding;
        cp.placement = llama_moe_offload_placement_cb;
        cp.user_data = this;

        ggml_backend_buffer_type_t moe_buft = fn_new(dev, &cp);
        if (moe_buft == nullptr) {
            throw std::runtime_error(format("MoE offload: cannot create the MoE offload buffer type for device %s", ggml_backend_dev_name(dev)));
        }
        it = bufts.emplace(dev, moe_buft).first;
        buft_free.emplace(dev, fn_free);
    }
    li.on_cuda = true;
    return it->second;
}

void llama_moe_offload::plan(const llama_hparams & hparams, bool verbose) {
    if (layers.empty()) {
        throw std::runtime_error("MoE offload: the model has no MoE expert tensors (ffn_*_exps)");
    }

    const int64_t n_expert = hparams.n_expert;
    std::string moe_layers;
    for (const auto & [il, li] : layers) {
        if (li.n_expert != n_expert) {
            throw std::runtime_error(format("MoE offload: layer %d has %" PRId64 " experts, expected %" PRId64, il, li.n_expert, n_expert));
        }
        moe_layers += (moe_layers.empty() ? "" : ",") + std::to_string(il);
    }

    // validate the counts against the model
    const std::string src = counts_source.empty() ? "routing counts" : counts_source;
    for (const auto & [il, row] : counts) {
        if (!layers.count(il)) {
            throw std::runtime_error(format("MoE offload: %s: layer %d is not a MoE layer of this model (MoE layers: %s); "
                "layer ids must be absolute block indices (N in blk.N)", src.c_str(), il, moe_layers.c_str()));
        }
        for (int32_t e = (int32_t) n_expert; e < n_experts_file; ++e) {
            if (row[e] > 0.0) {
                throw std::runtime_error(format("MoE offload: %s: layer %d has expert id %d, but the model has %" PRId64 " experts per layer",
                    src.c_str(), il, e, n_expert));
            }
        }
    }
    if (n_experts_file > n_expert) {
        throw std::runtime_error(format("MoE offload: %s: expert ids go up to %d, but the model has %" PRId64 " experts per layer",
            src.c_str(), n_experts_file - 1, n_expert));
    }

    const int32_t first_nextn = (int32_t) (hparams.n_layer_all - hparams.n_layer_nextn);
    std::vector<int32_t> sel_layers;
    for (const auto & [il, li] : layers) {
        if (counts.count(il)) {
            sel_layers.push_back(il);
        } else if (hparams.n_layer_nextn > 0 && il >= first_nextn) {
            LLAMA_LOG_WARN("%s: %s has no counts for MTP layer %d, all its experts go to CPU memory\n", __func__, src.c_str(), il);
            on_gpu[il] = std::vector<bool>(n_expert, false);
        } else {
            throw std::runtime_error(format("MoE offload: %s has no counts for MoE layer %d; "
                "layer ids must be absolute block indices (N in blk.N), MoE layers of this model: %s", src.c_str(), il, moe_layers.c_str()));
        }
    }

    std::vector<std::vector<double>> rows;
    size_t total_bytes = 0;
    for (int32_t il : sel_layers) {
        std::vector<double> row = counts.at(il);
        row.resize(n_expert, 0.0);
        rows.push_back(std::move(row));
        total_bytes += layers.at(il).expert_bytes * n_expert;
    }
    const int64_t n_pairs      = (int64_t) sel_layers.size() * n_expert;
    const size_t  expert_bytes = total_bytes / n_pairs;

    bool per_layer = false;
    const int64_t n_gpu = llama_moe_offload_n_gpu(params, (int64_t) sel_layers.size(), expert_bytes, per_layer);
    const auto sel = llama_moe_offload_select(rows, n_gpu, per_layer);
    for (size_t i = 0; i < sel_layers.size(); ++i) {
        on_gpu[sel_layers[i]] = sel[i];
    }
    planned = true;

    if (!verbose) {
        return;
    }

    // log the placement and write it in the format of plan_placement.py
    std::string json = format("{\n \"version\": 1,\n \"policy\": \"%s\",\n \"num_experts\": %" PRId64 ",\n \"source_counts\": \"%s\",\n \"layers\": {\n",
        per_layer ? "per-layer" : "global", n_expert, counts_source.c_str());

    double hits_all  = 0.0;
    double total_all = 0.0;
    int64_t n_used   = 0;
    size_t gpu_bytes = 0;
    size_t cpu_bytes = 0;
    int64_t k_min = n_expert;
    int64_t k_max = 0;
    std::string off_cuda_layers;

    LLAMA_LOG_INFO("%s: MoE offload placement (policy %s, %s):\n", __func__, per_layer ? "per-layer" : "global", src.c_str());
    for (size_t i = 0; i < sel_layers.size(); ++i) {
        const int32_t il = sel_layers[i];
        const layer_info & li = layers.at(il);
        const auto & row  = rows[i];
        const auto & g    = sel[i];

        double hits  = 0.0;
        double total = 0.0;
        std::string gpu_ids;
        std::string cpu_ids;
        int64_t k = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            total += row[e];
            std::string & ids = g[e] ? gpu_ids : cpu_ids;
            ids += (ids.empty() ? "" : ", ") + std::to_string(e);
            if (g[e]) {
                hits += row[e];
                k++;
            }
        }
        hits_all  += hits;
        total_all += total;
        n_used    += k;
        k_min = std::min(k_min, k);
        k_max = std::max(k_max, k);
        gpu_bytes += k * li.expert_bytes;
        cpu_bytes += (n_expert - k) * li.expert_bytes;
        if (li.off_cuda) {
            off_cuda_layers += (off_cuda_layers.empty() ? "" : ",") + std::to_string(il);
        }

        LLAMA_LOG_INFO("%s:   layer %3d: %3" PRId64 " experts GPU (%6.3f GiB), %3" PRId64 " CPU (%6.3f GiB), hit rate %.4f%s\n", __func__, il,
            k, k * li.expert_bytes / 1073741824.0, n_expert - k, (n_expert - k) * li.expert_bytes / 1073741824.0,
            total > 0.0 ? hits / total : 0.0, li.off_cuda ? " (not on a CUDA device: not applied)" : "");

        json += format("  \"%d\": {\"gpu\": [%s], \"cpu\": [%s], \"gpu_hit_rate\": %s}%s\n", il, gpu_ids.c_str(), cpu_ids.c_str(),
            total > 0.0 ? format("%.6f", hits / total).c_str() : "null", i + 1 < sel_layers.size() ? "," : "");
    }

    const double hit_rate = total_all > 0.0 ? hits_all / total_all : 0.0;
    LLAMA_LOG_INFO("%s: MoE offload: %" PRId64 " of %" PRId64 " experts on GPU (%" PRId64 " requested), %.3f GiB GPU, %.3f GiB CPU, weighted GPU hit rate %.4f\n",
        __func__, n_used, n_pairs, n_gpu, gpu_bytes / 1073741824.0, cpu_bytes / 1073741824.0, hit_rate);
    LLAMA_LOG_INFO("%s: MoE offload: mean expert size %zu bytes (--expert-bytes for plan_placement.py)\n", __func__, expert_bytes);
    if (!off_cuda_layers.empty()) {
        LLAMA_LOG_WARN("%s: MoE offload: layers %s are not on a CUDA device (e.g. --n-cpu-moe or -ngl), their placement is not applied\n",
            __func__, off_cuda_layers.c_str());
    }

    json += format(" },\n \"summary\": {\"num_layers\": %zu, \"gpu_experts\": %" PRId64 ", \"cpu_experts\": %" PRId64 ", "
        "\"weighted_gpu_hit_rate\": %.6f, \"min_gpu_experts_in_a_layer\": %" PRId64 ", \"max_gpu_experts_in_a_layer\": %" PRId64 ", "
        "\"expert_bytes\": %zu, \"gpu_gib\": %.3f, \"cpu_gib\": %.3f}\n}\n",
        sel_layers.size(), n_used, n_pairs - n_used, hit_rate, k_min, k_max, expert_bytes, gpu_bytes / 1073741824.0, cpu_bytes / 1073741824.0);

    if (!placement_out.empty()) {
        FILE * f = fopen(placement_out.c_str(), "w");
        if (f == nullptr) {
            throw std::runtime_error(format("MoE offload: cannot write %s", placement_out.c_str()));
        }
        fputs(json.c_str(), f);
        fclose(f);
        LLAMA_LOG_INFO("%s: MoE offload: placement written to %s\n", __func__, placement_out.c_str());
    }
}

bool llama_moe_offload::placement(const ggml_tensor * tensor, bool * on_gpu_out) const {
    GGML_ASSERT(planned);
    const auto it = tensor_layer.find(tensor->name);
    if (it == tensor_layer.end()) {
        return false;
    }
    const auto & g = on_gpu.at(it->second);
    GGML_ASSERT((int64_t) g.size() == tensor->ne[2]);
    std::copy(g.begin(), g.end(), on_gpu_out);
    return true;
}
