#include "llama-moe-placement.h"

#include "llama-impl.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

const llama_moe_placement::layer * llama_moe_placement::find_placed(int32_t il) const {
    auto it = std::lower_bound(layers.begin(), layers.end(), il, [](const layer & l, int32_t v) { return l.il < v; });
    return it != layers.end() && it->il == il && it->device >= 0 ? &*it : nullptr;
}

static const char * policy_name(llama_moe_offload_policy policy) {
    switch (policy) {
        case LLAMA_MOE_OFFLOAD_POLICY_GLOBAL:    return "global";
        case LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER: return "per-layer";
    }
    return "unknown";
}

llama_moe_placement llama_moe_placement_select(
        const std::vector<llama_moe_placement_layer> & layers, int64_t n_expert,
        const llama_moe_expert_count * counts, size_t n_counts,
        size_t budget, llama_moe_offload_policy policy) {
    if (policy != LLAMA_MOE_OFFLOAD_POLICY_GLOBAL && policy != LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER) {
        throw std::runtime_error(format("MoE offload: invalid policy %d", (int) policy));
    }
    if (layers.empty() || n_expert <= 0) {
        throw std::runtime_error("MoE offload: the model has no MoE layers");
    }

    llama_moe_placement res;
    res.n_expert = n_expert;

    std::map<int32_t, size_t> layer_idx;
    for (const auto & l : layers) {
        if (!layer_idx.emplace(l.il, 0).second) {
            throw std::runtime_error(format("MoE offload: layer %d is listed twice", l.il));
        }
    }
    res.layers.reserve(layers.size());
    for (const auto & l : layers) {
        res.layers.push_back({ l.il, l.device, l.expert_bytes, {}, 0.0, 0.0 });
    }
    std::sort(res.layers.begin(), res.layers.end(), [](const auto & a, const auto & b) { return a.il < b.il; });
    for (size_t i = 0; i < res.layers.size(); ++i) {
        layer_idx[res.layers[i].il] = i;
    }

    // [layer][expert] counts, with checks
    std::vector<std::vector<double>> cnt(res.layers.size(), std::vector<double>(n_expert, 0.0));
    std::vector<std::vector<bool>>   seen(res.layers.size(), std::vector<bool>(n_expert, false));
    std::vector<bool> layer_seen(res.layers.size(), false);
    for (size_t i = 0; i < n_counts; ++i) {
        const auto & c = counts[i];
        auto it = layer_idx.find(c.il);
        if (it == layer_idx.end()) {
            throw std::runtime_error(format("MoE offload: the counts have layer %d, which is not a MoE layer of the model (layers are absolute indices, as in blk.<il>)", c.il));
        }
        if (c.expert < 0 || c.expert >= n_expert) {
            throw std::runtime_error(format("MoE offload: the counts of layer %d have expert %d, the model has %" PRId64 " experts", c.il, c.expert, n_expert));
        }
        if (!std::isfinite(c.count) || c.count < 0.0) {
            throw std::runtime_error(format("MoE offload: the count of layer %d expert %d is %f, it must be a finite number >= 0", c.il, c.expert, c.count));
        }
        if (seen[it->second][c.expert]) {
            throw std::runtime_error(format("MoE offload: the counts have layer %d expert %d twice", c.il, c.expert));
        }
        seen[it->second][c.expert] = true;
        layer_seen[it->second] = true;
        cnt[it->second][c.expert] = c.count;
    }
    for (size_t i = 0; i < res.layers.size(); ++i) {
        if (!layer_seen[i]) {
            throw std::runtime_error(format("MoE offload: the counts have no entry for MoE layer %d", res.layers[i].il));
        }
    }

    // budget per device, in proportion to the expert bytes of its placed layers; the last device gets the rest
    std::map<int32_t, size_t> device_bytes;
    size_t total_bytes = 0;
    for (const auto & l : res.layers) {
        if (l.device >= 0) {
            device_bytes[l.device] += l.expert_bytes * n_expert;
            total_bytes            += l.expert_bytes * n_expert;
        }
    }
    std::map<int32_t, size_t> device_budget;
    size_t assigned = 0;
    for (auto it = device_bytes.begin(); it != device_bytes.end(); ++it) {
        size_t b = budget - assigned;
        if (std::next(it) != device_bytes.end()) {
            b = (size_t) ((long double) budget * it->second / total_bytes);
        }
        device_budget[it->first] = b;
        assigned += b;
    }
    if (!device_budget.empty()) {
        res.budgets.assign(device_budget.rbegin()->first + 1, 0);
        for (const auto & [dev, b] : device_budget) {
            res.budgets[dev] = b;
        }
    }

    for (auto & l : res.layers) {
        if (l.device >= 0) {
            l.on_device.assign(n_expert, false);
        }
    }

    for (const auto & [dev, b] : device_budget) {
        std::vector<size_t> dev_layers;
        size_t bytes_per_expert_all_layers = 0;
        for (size_t i = 0; i < res.layers.size(); ++i) {
            if (res.layers[i].device == dev) {
                dev_layers.push_back(i);
                bytes_per_expert_all_layers += res.layers[i].expert_bytes;
            }
        }

        if (policy == LLAMA_MOE_OFFLOAD_POLICY_GLOBAL) {
            std::vector<std::tuple<double, int32_t, int32_t, size_t>> pairs; // count, il, expert, layer index
            pairs.reserve(dev_layers.size() * n_expert);
            for (size_t i : dev_layers) {
                for (int32_t e = 0; e < n_expert; ++e) {
                    pairs.emplace_back(cnt[i][e], res.layers[i].il, e, i);
                }
            }
            std::sort(pairs.begin(), pairs.end(), [](const auto & a, const auto & b) {
                if (std::get<0>(a) != std::get<0>(b)) {
                    return std::get<0>(a) > std::get<0>(b);
                }
                return std::make_pair(std::get<1>(a), std::get<2>(a)) < std::make_pair(std::get<1>(b), std::get<2>(b));
            });
            size_t used = 0;
            for (const auto & [c, il, e, i] : pairs) {
                if (used + res.layers[i].expert_bytes > b) {
                    break;
                }
                used += res.layers[i].expert_bytes;
                res.layers[i].on_device[e] = true;
            }
        } else {
            const int64_t k = bytes_per_expert_all_layers == 0 ? 0 : std::min<int64_t>(n_expert, b / bytes_per_expert_all_layers);
            for (size_t i : dev_layers) {
                std::vector<int32_t> order(n_expert);
                for (int32_t e = 0; e < n_expert; ++e) {
                    order[e] = e;
                }
                std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b2) { return cnt[i][a] > cnt[i][b2]; });
                for (int64_t j = 0; j < k; ++j) {
                    res.layers[i].on_device[order[j]] = true;
                }
            }
        }
    }

    for (size_t i = 0; i < res.layers.size(); ++i) {
        auto & l = res.layers[i];
        for (int32_t e = 0; e < n_expert; ++e) {
            l.count_total  += cnt[i][e];
            l.count_device += !l.on_device.empty() && l.on_device[e] ? cnt[i][e] : 0.0;
        }
    }

    return res;
}

// e.g. "0-3,7,9-12"
static std::string format_experts(const std::vector<bool> & on_device) {
    std::string res;
    for (size_t e = 0; e < on_device.size(); ) {
        if (!on_device[e]) {
            e++;
            continue;
        }
        size_t end = e;
        while (end + 1 < on_device.size() && on_device[end + 1]) {
            end++;
        }
        res += (res.empty() ? "" : ",") + std::to_string(e) + (end > e ? "-" + std::to_string(end) : "");
        e = end + 1;
    }
    return res.empty() ? "none" : res;
}

void llama_moe_placement_print(const llama_moe_placement & placement, llama_moe_offload_policy policy) {
    double count_device = 0.0;
    double count_total  = 0.0;
    size_t n_device = 0;
    size_t n_host   = 0;
    size_t bytes_device = 0;
    size_t bytes_host   = 0;

    for (const auto & l : placement.layers) {
        const size_t n_dev = std::count(l.on_device.begin(), l.on_device.end(), true);
        const size_t n_hst = placement.n_expert - n_dev;
        if (l.device >= 0) {
            LLAMA_LOG_INFO("%s: layer %3d: device %d: %3zu experts in device memory (%8.2f MiB), %3zu in host memory (%8.2f MiB), %6.2f%% of routed tokens from device memory, expert bytes %zu, device experts: %s\n",
                __func__, l.il, l.device, n_dev, n_dev*l.expert_bytes/1024.0/1024.0, n_hst, n_hst*l.expert_bytes/1024.0/1024.0,
                l.count_total > 0.0 ? 100.0*l.count_device/l.count_total : 0.0, l.expert_bytes, format_experts(l.on_device).c_str());
        } else {
            LLAMA_LOG_INFO("%s: layer %3d: not placed (CPU layer or tensor override)\n", __func__, l.il);
        }
        count_device += l.count_device;
        count_total  += l.count_total;
        n_device     += n_dev;
        n_host       += n_hst;
        bytes_device += n_dev*l.expert_bytes;
        bytes_host   += n_hst*l.expert_bytes;
    }

    for (size_t d = 0; d < placement.budgets.size(); ++d) {
        LLAMA_LOG_INFO("%s: device %zu: budget %.2f MiB\n", __func__, d, placement.budgets[d]/1024.0/1024.0);
    }
    LLAMA_LOG_INFO("%s: policy %s: %zu experts in device memory (%.2f MiB), %zu in host memory (%.2f MiB), weighted device hit rate %.4f\n",
        __func__, policy_name(policy), n_device, bytes_device/1024.0/1024.0, n_host, bytes_host/1024.0/1024.0,
        count_total > 0.0 ? count_device/count_total : 0.0);
}
