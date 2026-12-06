#include "llama-moe-offload.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

// "0-2,5,7-9"
static std::string llama_moe_offload_fmt_ids(const std::vector<int32_t> & ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ) {
        size_t j = i;
        while (j + 1 < ids.size() && ids[j + 1] == ids[j] + 1) {
            j++;
        }
        s += (s.empty() ? "" : ",") + std::to_string(ids[i]) + (j > i ? "-" + std::to_string(ids[j]) : "");
        i = j + 1;
    }
    return s.empty() ? "none" : s;
}

llama_moe_offload_counts llama_moe_offload_parse_counts(
        const llama_moe_offload_count * counts, size_t n_counts, const std::vector<int32_t> & moe_layers, int64_t n_expert) {
    if (n_expert <= 0 || moe_layers.empty()) {
        throw std::runtime_error("MoE offload: the model has no MoE layers");
    }
    if (counts == nullptr || n_counts == 0) {
        throw std::runtime_error("MoE offload: the routing counts are empty");
    }

    llama_moe_offload_counts res;
    std::map<int32_t, std::vector<bool>> seen;
    for (int32_t il : moe_layers) {
        res[il].assign(n_expert, 0.0);
        seen[il].assign(n_expert, false);
    }

    std::vector<int32_t> sorted_layers(moe_layers);
    std::sort(sorted_layers.begin(), sorted_layers.end());

    for (size_t i = 0; i < n_counts; i++) {
        const llama_moe_offload_count & c = counts[i];
        const std::string where = "MoE offload: routing count for layer " + std::to_string(c.layer) + ", expert " + std::to_string(c.expert) + ": ";

        auto it = res.find(c.layer);
        if (it == res.end()) {
            throw std::runtime_error(where + "layer is not a MoE layer of this model (layers are block indices blk.N; MoE layers: " +
                llama_moe_offload_fmt_ids(sorted_layers) + ")");
        }
        if (c.expert < 0 || c.expert >= n_expert) {
            throw std::runtime_error(where + "expert must be in [0, " + std::to_string(n_expert) + ")");
        }
        if (!std::isfinite(c.count) || c.count < 0.0) {
            throw std::runtime_error(where + "count must be a finite number >= 0");
        }
        if (seen[c.layer][c.expert]) {
            throw std::runtime_error(where + "duplicate entry");
        }
        seen[c.layer][c.expert] = true;
        it->second[c.expert] = c.count;
    }

    return res;
}

// experts of a layer ranked by count (desc), then expert (asc)
static std::vector<int64_t> llama_moe_offload_rank(const std::vector<double> & counts) {
    std::vector<int64_t> idx(counts.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
        return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
    });
    return idx;
}

llama_moe_offload_placement llama_moe_offload_select(
        const llama_moe_offload_counts & counts, const std::vector<llama_moe_offload_layer> & layers, const llama_moe_offload_params & params) {
    if (params.budget < 0) {
        throw std::runtime_error("MoE offload: the budget must be >= 0");
    }
    switch (params.budget_type) {
        case LLAMA_MOE_OFFLOAD_BUDGET_EXPERTS:
        case LLAMA_MOE_OFFLOAD_BUDGET_EXPERTS_PER_LAYER:
        case LLAMA_MOE_OFFLOAD_BUDGET_BYTES:
            break;
        case LLAMA_MOE_OFFLOAD_BUDGET_NONE:
        default:
            throw std::runtime_error("MoE offload: no budget given (number of experts, experts per layer or bytes)");
    }
    if (params.policy != LLAMA_MOE_OFFLOAD_POLICY_GLOBAL && params.policy != LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER) {
        throw std::runtime_error("MoE offload: invalid policy");
    }

    std::map<int32_t, std::vector<llama_moe_offload_layer>> by_dev;
    llama_moe_offload_placement res;
    for (const auto & l : layers) {
        const auto it = counts.find(l.il);
        if (it == counts.end()) {
            throw std::runtime_error("MoE offload: no counts for placed layer " + std::to_string(l.il));
        }
        res[l.il].assign(it->second.size(), false);
        by_dev[l.dev].push_back(l);
    }

    const bool per_layer = params.policy == LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER || params.budget_type == LLAMA_MOE_OFFLOAD_BUDGET_EXPERTS_PER_LAYER;

    for (auto & [dev, dev_layers] : by_dev) {
        std::sort(dev_layers.begin(), dev_layers.end(), [](const auto & a, const auto & b) { return a.il < b.il; });

        const int64_t n_layer = (int64_t) dev_layers.size();
        int64_t n_pairs = 0;
        for (const auto & l : dev_layers) {
            n_pairs += (int64_t) counts.at(l.il).size();
        }

        if (per_layer) {
            int64_t k = 0;
            switch (params.budget_type) {
                case LLAMA_MOE_OFFLOAD_BUDGET_EXPERTS:
                    k = std::min(params.budget, n_pairs) / n_layer;
                    break;
                case LLAMA_MOE_OFFLOAD_BUDGET_EXPERTS_PER_LAYER:
                    k = params.budget;
                    break;
                case LLAMA_MOE_OFFLOAD_BUDGET_BYTES: {
                    size_t layer_set_size = 0; // one expert of every layer
                    for (const auto & l : dev_layers) {
                        layer_set_size += l.expert_size;
                    }
                    k = layer_set_size == 0 ? n_pairs : (int64_t) ((size_t) params.budget / layer_set_size);
                } break;
                default:
                    GGML_ABORT("unreachable");
            }
            for (const auto & l : dev_layers) {
                const auto & c = counts.at(l.il);
                const auto rank = llama_moe_offload_rank(c);
                const int64_t kl = std::min<int64_t>(k, (int64_t) c.size());
                for (int64_t i = 0; i < kl; i++) {
                    res[l.il][rank[i]] = true;
                }
            }
            continue;
        }

        // global: (count, layer, expert) pairs of the device in rank order
        std::vector<std::tuple<double, int32_t, int64_t, size_t>> pairs;
        pairs.reserve(n_pairs);
        for (const auto & l : dev_layers) {
            const auto & c = counts.at(l.il);
            for (int64_t e = 0; e < (int64_t) c.size(); e++) {
                pairs.emplace_back(c[e], l.il, e, l.expert_size);
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const auto & a, const auto & b) {
            if (std::get<0>(a) != std::get<0>(b)) {
                return std::get<0>(a) > std::get<0>(b);
            }
            if (std::get<1>(a) != std::get<1>(b)) {
                return std::get<1>(a) < std::get<1>(b);
            }
            return std::get<2>(a) < std::get<2>(b);
        });

        if (params.budget_type == LLAMA_MOE_OFFLOAD_BUDGET_EXPERTS) {
            const int64_t n = std::min(params.budget, n_pairs);
            for (int64_t i = 0; i < n; i++) {
                res[std::get<1>(pairs[i])][std::get<2>(pairs[i])] = true;
            }
        } else {
            GGML_ASSERT(params.budget_type == LLAMA_MOE_OFFLOAD_BUDGET_BYTES);
            size_t used = 0;
            for (const auto & p : pairs) {
                if (used + std::get<3>(p) > (size_t) params.budget) {
                    break;
                }
                used += std::get<3>(p);
                res[std::get<1>(p)][std::get<2>(p)] = true;
            }
        }
    }

    return res;
}

std::vector<ggml_backend_placed_range> llama_moe_offload_ranges(
        const std::vector<bool> & on_device, size_t expert_size, size_t alloc_size, size_t granularity, llama_moe_offload_rounding rounding) {
    const size_t n_expert = on_device.size();
    GGML_ASSERT(n_expert > 0 && expert_size > 0 && granularity > 0);
    GGML_ASSERT(alloc_size >= n_expert * expert_size);

    const auto align_down = [granularity](size_t x) { return x / granularity * granularity; };
    const auto align_up   = [granularity](size_t x) { return (x + granularity - 1) / granularity * granularity; };

    const size_t total = align_up(alloc_size);

    // maximal runs of experts with the same placement: [previous end, end)
    struct run {
        size_t end;
        bool   on_device;
    };
    std::vector<run> runs;
    for (size_t e = 0; e < n_expert; e++) {
        if (!runs.empty() && runs.back().on_device == on_device[e]) {
            runs.back().end = (e + 1) * expert_size;
        } else {
            runs.push_back({ (e + 1) * expert_size, on_device[e] });
        }
    }
    runs.back().end = total;

    // snap each boundary once: the shared granule goes to the device run with GPU_UP and to the host run with GPU_DOWN
    std::vector<ggml_backend_placed_range> res;
    size_t prev = 0;
    for (size_t i = 0; i < runs.size(); i++) {
        const size_t begin = prev;
        size_t end;
        if (i + 1 == runs.size()) {
            end = total;
        } else {
            const bool granule_to_this = runs[i].on_device == (rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
            end = granule_to_this ? align_up(runs[i].end) : align_down(runs[i].end);
            end = std::min(std::max(end, begin), total);
        }
        prev = end;
        if (end == begin) {
            continue; // run shorter than a granule, its bytes go to the neighbour
        }
        if (!res.empty() && res.back().on_device == runs[i].on_device) {
            res.back().size += end - begin;
        } else {
            res.push_back({ begin, end - begin, runs[i].on_device });
        }
    }

    size_t expect = 0;
    for (const auto & r : res) {
        GGML_ASSERT(r.offset == expect && r.offset % granularity == 0 && r.size % granularity == 0 && r.size > 0);
        expect += r.size;
    }
    GGML_ASSERT(expect == total);

    return res;
}

size_t llama_moe_offload_device_bytes(const std::vector<ggml_backend_placed_range> & ranges, size_t limit) {
    size_t res = 0;
    for (const auto & r : ranges) {
        if (r.on_device && r.offset < limit) {
            res += std::min(r.offset + r.size, limit) - r.offset;
        }
    }
    return res;
}
