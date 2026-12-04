#include "llama-moe-offload.h"

#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

static std::string ids_str(const std::vector<int32_t> & ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ) {
        size_t j = i;
        while (j + 1 < ids.size() && ids[j + 1] == ids[j] + 1) {
            j++;
        }
        if (!s.empty()) {
            s += ",";
        }
        s += j == i ? std::to_string(ids[i]) : std::to_string(ids[i]) + "-" + std::to_string(ids[j]);
        i = j + 1;
    }
    return s;
}

static const char * policy_name(llama_moe_offload_policy policy) {
    return policy == LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER ? "per-layer" : "global";
}

static const char * kind_name(ggml_backend_placed_kind kind) {
    return kind == GGML_BACKEND_PLACED_EGM ? "egm" : "numa";
}

//
// pure core
//

llama_moe_counts llama_moe_offload_validate_counts(
        const llama_moe_offload_count * counts, size_t n_counts, const std::vector<int32_t> & moe_layers, int32_t n_expert) {
    if (n_expert <= 0) {
        throw std::runtime_error("MoE offload: the model has no experts");
    }

    llama_moe_counts res;
    res.n_expert = n_expert;
    for (int32_t il : moe_layers) {
        res.layers[il].assign(n_expert, 0.0);
    }

    std::set<int32_t> unknown;
    std::set<int32_t> seen;
    std::set<std::pair<int32_t, int32_t>> pairs;
    for (size_t i = 0; i < n_counts; ++i) {
        const auto & c = counts[i];
        auto it = res.layers.find(c.layer);
        if (it == res.layers.end()) {
            unknown.insert(c.layer);
            continue;
        }
        if (c.expert < 0 || c.expert >= n_expert) {
            throw std::runtime_error(format("MoE offload: layer %d has expert id %d, the model has experts 0-%d", c.layer, c.expert, n_expert - 1));
        }
        if (!std::isfinite(c.count) || c.count < 0.0) {
            throw std::runtime_error(format("MoE offload: layer %d expert %d has count %g, counts must be finite and >= 0", c.layer, c.expert, c.count));
        }
        if (!pairs.insert({c.layer, c.expert}).second) {
            throw std::runtime_error(format("MoE offload: layer %d expert %d appears more than once", c.layer, c.expert));
        }
        seen.insert(c.layer);
        it->second[c.expert] = c.count;
    }

    std::vector<int32_t> missing;
    for (int32_t il : moe_layers) {
        if (seen.count(il) == 0) {
            missing.push_back(il);
        }
    }
    if (!unknown.empty() || !missing.empty()) {
        throw std::runtime_error(format(
            "MoE offload: the layers of the counts do not match the MoE layers of the model (layer ids are absolute block indices blk.N); "
            "MoE layers of the model: [%s], not MoE layers: [%s], MoE layers without counts: [%s]",
            ids_str(moe_layers).c_str(),
            ids_str(std::vector<int32_t>(unknown.begin(), unknown.end())).c_str(),
            ids_str(missing).c_str()));
    }

    return res;
}

llama_moe_budget llama_moe_offload_resolve_budget(
        const llama_moe_offload_params & params, size_t n_layers, int32_t n_expert, uint64_t expert_bytes) {
    const double b = params.budget;
    if (!std::isfinite(b) || b < 0.0) {
        throw std::runtime_error(format("MoE offload: invalid budget %g", b));
    }
    const bool integral = std::floor(b) == b;

    llama_moe_budget res;
    res.policy = params.policy;

    switch (params.budget_type) {
        case LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS:
            if (!integral) {
                throw std::runtime_error(format("MoE offload: the number of GPU experts must be an integer, got %g", b));
            }
            res.n_gpu = (int64_t) b;
            break;
        case LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS_PER_LAYER:
            if (!integral) {
                throw std::runtime_error(format("MoE offload: the number of GPU experts per layer must be an integer, got %g", b));
            }
            res.policy = LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER;
            res.n_gpu  = (int64_t) b * (int64_t) n_layers;
            break;
        case LLAMA_MOE_OFFLOAD_BUDGET_GPU_GIB:
            if (expert_bytes == 0) {
                throw std::runtime_error("MoE offload: the GiB budget needs a non-zero expert size");
            }
            res.n_gpu = (int64_t) std::floor(b * 1073741824.0 / (double) expert_bytes);
            break;
        default:
            throw std::runtime_error("MoE offload: a budget is required (GPU experts, GPU experts per layer or GPU GiB)");
    }

    res.n_gpu = std::max<int64_t>(0, std::min<int64_t>(res.n_gpu, (int64_t) n_layers * n_expert));
    return res;
}

llama_moe_placement llama_moe_offload_select(const llama_moe_counts & counts, const llama_moe_budget & budget) {
    const int32_t n_expert = counts.n_expert;

    llama_moe_placement res;
    for (const auto & [il, _] : counts.layers) {
        res.on_gpu[il].assign(n_expert, false);
    }
    if (counts.layers.empty()) {
        return res;
    }

    if (budget.policy == LLAMA_MOE_OFFLOAD_POLICY_GLOBAL) {
        std::vector<std::tuple<double, int32_t, int32_t>> pairs;
        pairs.reserve(counts.layers.size() * n_expert);
        for (const auto & [il, c] : counts.layers) {
            for (int32_t e = 0; e < n_expert; ++e) {
                pairs.emplace_back(c[e], il, e);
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
        for (int64_t i = 0; i < budget.n_gpu; ++i) {
            res.on_gpu[std::get<1>(pairs[i])][std::get<2>(pairs[i])] = true;
        }
    } else {
        const int64_t k = budget.n_gpu / (int64_t) counts.layers.size();
        for (const auto & [il, c] : counts.layers) {
            std::vector<int32_t> ranked(n_expert);
            for (int32_t e = 0; e < n_expert; ++e) {
                ranked[e] = e;
            }
            std::sort(ranked.begin(), ranked.end(), [&c](int32_t a, int32_t b) {
                return c[a] != c[b] ? c[a] > c[b] : a < b;
            });
            for (int64_t i = 0; i < k; ++i) {
                res.on_gpu[il][ranked[i]] = true;
            }
        }
    }

    return res;
}

llama_moe_runs llama_moe_offload_align_runs(
        const std::vector<bool> & on_gpu, size_t slab, size_t data_size, size_t gran, llama_moe_offload_rounding rounding) {
    const size_t n_expert = on_gpu.size();
    if (n_expert == 0 || slab == 0 || gran == 0 || data_size < n_expert * slab) {
        throw std::runtime_error(format("MoE offload: invalid layout (n_expert = %zu, slab = %zu, data_size = %zu, gran = %zu)",
            n_expert, slab, data_size, gran));
    }

    auto align_down = [gran](size_t x) { return x / gran * gran; };
    auto align_up   = [gran](size_t x) { return (x + gran - 1) / gran * gran; };

    // requested runs: maximal spans of experts with the same placement, the padding after the last expert goes with it
    std::vector<ggml_backend_placed_run> req;
    for (size_t e = 0; e < n_expert; ++e) {
        if (e == 0 || on_gpu[e] != on_gpu[e - 1]) {
            req.push_back({ e * slab, 0, (bool) on_gpu[e] });
        }
        req.back().end = (e + 1) * slab;
    }
    req.back().end = data_size;

    llama_moe_runs res;
    res.mapped_size = align_up(data_size);

    size_t prev_end = 0;
    for (size_t i = 0; i < req.size(); ++i) {
        const size_t begin = prev_end;
        size_t end;
        if (i + 1 == req.size()) {
            end = res.mapped_size;
        } else {
            if (req[i].end % gran != 0) {
                res.n_unaligned++;
            }
            const bool page_to_this_run = req[i].on_device == (rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
            end = page_to_this_run ? align_up(req[i].end) : align_down(req[i].end);
            end = std::max(end, begin);
        }
        prev_end = end;
        if (end == begin) {
            continue; // shorter than a page after rounding, its bytes go to the neighbour
        }
        if (!res.runs.empty() && res.runs.back().on_device == req[i].on_device) {
            res.runs.back().end = end;
        } else {
            res.runs.push_back({ begin, end, req[i].on_device });
        }
    }

    int64_t req_gpu = 0;
    int64_t eff_gpu = 0;
    for (const auto & r : req) {
        if (r.on_device) {
            req_gpu += (int64_t) (r.end - r.begin);
        }
    }
    for (const auto & r : res.runs) {
        GGML_ASSERT(r.begin % gran == 0 && r.end % gran == 0 && r.end > r.begin);
        if (r.on_device) {
            eff_gpu += (int64_t) (std::min(r.end, data_size) - std::min(r.begin, data_size));
        }
    }
    GGML_ASSERT(res.runs.front().begin == 0 && res.runs.back().end == res.mapped_size);
    res.gpu_bytes_delta = eff_gpu - req_gpu;

    return res;
}

llama_moe_backend_choice llama_moe_offload_choose_backend(
        llama_moe_offload_backend backend, size_t slab, size_t egm_gran, size_t numa_gran) {
    switch (backend) {
        case LLAMA_MOE_OFFLOAD_BACKEND_AUTO:
            // numa first: on GH200 the GPU reads host numa pages about 3x faster than host egm chunks
            if (numa_gran > 0) {
                return { GGML_BACKEND_PLACED_NUMA, numa_gran };
            }
            if (egm_gran > 0 && slab % egm_gran == 0) {
                return { GGML_BACKEND_PLACED_EGM, egm_gran };
            }
            if (egm_gran > 0) {
                throw std::runtime_error(format(
                    "MoE offload: the numa backend is not available on this device and expert size %zu B is not a multiple of the egm granularity %zu B",
                    slab, egm_gran));
            }
            throw std::runtime_error("MoE offload: neither the egm nor the numa backend is available on this device");
        case LLAMA_MOE_OFFLOAD_BACKEND_EGM:
            if (egm_gran == 0) {
                throw std::runtime_error("MoE offload: the egm backend is not available on this device");
            }
            if (slab % egm_gran != 0) {
                throw std::runtime_error(format(
                    "MoE offload: expert size %zu B is not a multiple of the egm granularity %zu B, so egm cannot place single experts; use the numa or auto backend",
                    slab, egm_gran));
            }
            return { GGML_BACKEND_PLACED_EGM, egm_gran };
        case LLAMA_MOE_OFFLOAD_BACKEND_NUMA:
            if (numa_gran == 0) {
                throw std::runtime_error("MoE offload: the numa backend is not available on this device (needs ATS and device memory exposed as a NUMA node)");
            }
            return { GGML_BACKEND_PLACED_NUMA, numa_gran };
    }
    throw std::runtime_error(format("MoE offload: unknown backend %d", (int) backend));
}

//
// allocation
//

static void log_placement(
        const llama_moe_counts & counts, const llama_moe_placement & placement, const llama_moe_budget & budget,
        const std::map<int32_t, uint64_t> & layer_bytes, uint64_t expert_bytes, bool uniform) {
    const double GiB = 1024.0 * 1024.0 * 1024.0;

    LLAMA_LOG_INFO("%s: MoE offload: policy = %s, GPU experts = %lld of %lld, expert size = %llu B per layer (%s)\n", __func__,
        policy_name(budget.policy), (long long) budget.n_gpu, (long long) (counts.layers.size() * counts.n_expert),
        (unsigned long long) expert_bytes, uniform ? "same in all layers" : "ceil of the mean over layers, used for the GiB budget");
    if (budget.policy == LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER && budget.n_gpu % (int64_t) counts.layers.size() != 0) {
        LLAMA_LOG_INFO("%s: MoE offload: per-layer policy uses %lld experts per layer, %lld budget slot(s) unused\n", __func__,
            (long long) (budget.n_gpu / (int64_t) counts.layers.size()), (long long) (budget.n_gpu % (int64_t) counts.layers.size()));
    }

    double hits_all = 0.0;
    double total_all = 0.0;
    int64_t n_gpu_all = 0;
    double gib_gpu_all = 0.0;
    double gib_cpu_all = 0.0;
    for (const auto & [il, c] : counts.layers) {
        const auto & g = placement.on_gpu.at(il);
        std::vector<int32_t> gpu_ids;
        double hits = 0.0;
        double total = 0.0;
        for (int32_t e = 0; e < counts.n_expert; ++e) {
            total += c[e];
            if (g[e]) {
                gpu_ids.push_back(e);
                hits += c[e];
            }
        }
        const int32_t n_gpu = (int32_t) gpu_ids.size();
        const double gib_gpu = n_gpu * (double) layer_bytes.at(il) / GiB;
        const double gib_cpu = (counts.n_expert - n_gpu) * (double) layer_bytes.at(il) / GiB;
        hits_all += hits;
        total_all += total;
        n_gpu_all += n_gpu;
        gib_gpu_all += gib_gpu;
        gib_cpu_all += gib_cpu;
        LLAMA_LOG_INFO("%s: MoE offload: layer %3d: gpu %3d/%d experts %7.3f GiB, cpu %3d experts %7.3f GiB, gpu hit rate %s, gpu experts = [%s]\n", __func__,
            il, n_gpu, counts.n_expert, gib_gpu, counts.n_expert - n_gpu, gib_cpu,
            total > 0.0 ? format("%.6f", hits / total).c_str() : "n/a", ids_str(gpu_ids).c_str());
    }
    LLAMA_LOG_INFO("%s: MoE offload: total: gpu %lld experts %.3f GiB, cpu %lld experts %.3f GiB, weighted gpu hit rate %s\n", __func__,
        (long long) n_gpu_all, gib_gpu_all, (long long) (counts.layers.size() * counts.n_expert) - n_gpu_all, gib_cpu_all,
        total_all > 0.0 ? format("%.6f", hits_all / total_all).c_str() : "n/a");
}

std::vector<ggml_backend_buffer_ptr> llama_moe_offload_alloc(
        const llama_moe_offload_params & params, const std::vector<llama_moe_placed_tensor> & tensors, int32_t n_expert) {
    if (tensors.empty()) {
        throw std::runtime_error("MoE offload: the model has no expert weights in device memory");
    }

    std::map<int32_t, uint64_t> layer_bytes;
    for (const auto & pt : tensors) {
        const ggml_tensor * t = pt.tensor;
        if (t->ne[2] != n_expert || t->ne[3] != 1 || !ggml_is_contiguous(t)) {
            throw std::runtime_error(format("MoE offload: expert weight %s must be contiguous with %d experts in dim 2", t->name, n_expert));
        }
        layer_bytes[pt.layer] += t->nb[2];
    }

    std::vector<int32_t> moe_layers;
    uint64_t sum_bytes = 0;
    for (const auto & [il, bytes] : layer_bytes) {
        moe_layers.push_back(il);
        sum_bytes += bytes;
    }
    const uint64_t expert_bytes = (sum_bytes + moe_layers.size() - 1) / moe_layers.size();
    const bool uniform = std::all_of(layer_bytes.begin(), layer_bytes.end(), [&](const auto & lb) { return lb.second == expert_bytes; });

    const llama_moe_counts    counts    = llama_moe_offload_validate_counts(params.counts, params.n_counts, moe_layers, n_expert);
    const llama_moe_budget    budget    = llama_moe_offload_resolve_budget(params, moe_layers.size(), n_expert, expert_bytes);
    const llama_moe_placement placement = llama_moe_offload_select(counts, budget);

    log_placement(counts, placement, budget, layer_bytes, expert_bytes, uniform);

    struct dev_procs {
        ggml_backend_placed_buffer_alloc_t alloc;
        size_t egm_gran;
        size_t numa_gran;
    };
    std::map<ggml_backend_dev_t, dev_procs> devs;

    struct group_stats {
        size_t  slab;
        size_t  gran;
        int32_t n_tensors   = 0;
        int32_t n_unaligned = 0;
        int64_t gpu_delta   = 0;
    };
    std::map<std::tuple<std::string, ggml_backend_placed_kind, size_t>, group_stats> groups;

    std::vector<ggml_backend_buffer_ptr> bufs;
    size_t bytes_dev  = 0;
    size_t bytes_host = 0;
    for (const auto & pt : tensors) {
        ggml_tensor * t = pt.tensor;
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(pt.buft);
        GGML_ASSERT(dev != nullptr);

        auto it = devs.find(dev);
        if (it == devs.end()) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto gran_fn  = (ggml_backend_placed_granularity_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_granularity");
            auto alloc_fn = (ggml_backend_placed_buffer_alloc_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_buffer_alloc");
            if (gran_fn == nullptr || alloc_fn == nullptr) {
                throw std::runtime_error(format("MoE offload: device %s does not support placed buffers", ggml_backend_dev_name(dev)));
            }
            dev_procs d = { alloc_fn, gran_fn(dev, GGML_BACKEND_PLACED_EGM), gran_fn(dev, GGML_BACKEND_PLACED_NUMA) };
            LLAMA_LOG_INFO("%s: MoE offload: device %s: egm granularity %zu B, numa granularity (page size) %zu B (0 = not available)\n", __func__,
                ggml_backend_dev_name(dev), d.egm_gran, d.numa_gran);
            it = devs.emplace(dev, d).first;
        }
        const dev_procs & d = it->second;

        const size_t slab      = t->nb[2];
        const size_t data_size = ggml_backend_buft_get_alloc_size(pt.buft, t);

        llama_moe_backend_choice choice;
        try {
            choice = llama_moe_offload_choose_backend(params.backend, slab, d.egm_gran, d.numa_gran);
        } catch (const std::exception & e) {
            throw std::runtime_error(format("%s (tensor %s on %s)", e.what(), t->name, ggml_backend_dev_name(dev)));
        }

        const llama_moe_offload_rounding rounding = choice.kind == GGML_BACKEND_PLACED_NUMA ? params.numa_rounding : LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP;
        const llama_moe_runs runs = llama_moe_offload_align_runs(placement.on_gpu.at(pt.layer), slab, data_size, choice.gran, rounding);
        if (choice.kind == GGML_BACKEND_PLACED_EGM) {
            GGML_ASSERT(runs.n_unaligned == 0 && runs.gpu_bytes_delta == 0);
        }

        ggml_backend_buffer_t buf = d.alloc(dev, choice.kind, runs.runs.data(), runs.runs.size());
        if (buf == nullptr) {
            throw std::runtime_error(format("MoE offload: failed to allocate the %s placed buffer for %s (%.2f MiB), see the log above",
                kind_name(choice.kind), t->name, runs.mapped_size / 1024.0 / 1024.0));
        }
        bufs.emplace_back(buf);
        if (ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(format("MoE offload: failed to initialize tensor %s in its placed buffer", t->name));
        }

        for (const auto & r : runs.runs) {
            (r.on_device ? bytes_dev : bytes_host) += r.end - r.begin;
        }

        std::string name = t->name;
        if (name.rfind("blk.", 0) == 0 && name.find('.', 4) != std::string::npos) {
            name = name.substr(name.find('.', 4) + 1);
        }
        auto & g = groups[{ name, choice.kind, slab }];
        g.slab = slab;
        g.gran = choice.gran;
        g.n_tensors++;
        g.n_unaligned += runs.n_unaligned;
        g.gpu_delta += runs.gpu_bytes_delta;
    }

    for (const auto & [key, g] : groups) {
        const auto & [name, kind, slab] = key;
        if (kind == GGML_BACKEND_PLACED_EGM) {
            LLAMA_LOG_INFO("%s: MoE offload: %-24s %3d tensors -> egm: expert size %zu B is a multiple of the egm granularity %zu B%s\n", __func__,
                name.c_str(), g.n_tensors, g.slab, g.gran,
                params.backend == LLAMA_MOE_OFFLOAD_BACKEND_AUTO ? " (auto: numa not available)" : "");
        } else {
            LLAMA_LOG_INFO("%s: MoE offload: %-24s %3d tensors -> numa: expert size %zu B, page size %zu B, rounding %s, %d boundaries rounded, gpu bytes vs requested %+.3f MiB%s\n", __func__,
                name.c_str(), g.n_tensors, g.slab, g.gran,
                params.numa_rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN ? "gpu-down" : "gpu-up",
                g.n_unaligned, g.gpu_delta / 1024.0 / 1024.0,
                params.backend == LLAMA_MOE_OFFLOAD_BACKEND_AUTO ? " (auto: numa is preferred, host reads are faster than egm)" : "");
        }
    }
    LLAMA_LOG_INFO("%s: MoE offload: placed expert buffers: %.3f GiB device, %.3f GiB host\n", __func__,
        bytes_dev / 1024.0 / 1024.0 / 1024.0, bytes_host / 1024.0 / 1024.0 / 1024.0);

    return bufs;
}
