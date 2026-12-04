#include "llama-moe-offload.h"

#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <tuple>

static const char * moe_offload_policy_name(llama_moe_offload_policy policy) {
    return policy == LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER ? "per-layer" : "global";
}

static const char * moe_offload_backend_name(llama_moe_offload_backend backend) {
    switch (backend) {
        case LLAMA_MOE_OFFLOAD_BACKEND_AUTO: return "auto";
        case LLAMA_MOE_OFFLOAD_BACKEND_EGM:  return "egm";
        case LLAMA_MOE_OFFLOAD_BACKEND_NUMA: return "numa";
        case LLAMA_MOE_OFFLOAD_BACKEND_UVM:  return "uvm";
    }
    return "?";
}

static const char * moe_offload_rounding_name(llama_moe_offload_rounding rounding) {
    return rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN ? "gpu-down" : "gpu-up";
}

// compact list of expert ids, e.g. "0-3,7,9-12"
static std::string moe_offload_ids_str(const std::vector<bool> & gpu, bool value) {
    std::string s;
    const int n = (int) gpu.size();
    for (int i = 0; i < n; i++) {
        if (gpu[i] != value) {
            continue;
        }
        int j = i;
        while (j + 1 < n && gpu[j + 1] == value) {
            j++;
        }
        if (!s.empty()) {
            s += ",";
        }
        s += j > i ? format("%d-%d", i, j) : format("%d", i);
        i = j;
    }
    return s.empty() ? "-" : s;
}

llama_moe_offload_counts_t llama_moe_offload_make_counts(
        const llama_moe_offload_count * counts, size_t n_counts, const std::vector<int32_t> & moe_layers, int32_t n_expert) {
    const std::set<int32_t> model_layers(moe_layers.begin(), moe_layers.end());
    std::string model_layers_str;
    for (int32_t il : model_layers) {
        model_layers_str += (model_layers_str.empty() ? "" : ",") + std::to_string(il);
    }

    llama_moe_offload_counts_t result;
    std::set<std::pair<int32_t, int32_t>> seen;
    for (size_t i = 0; i < n_counts; i++) {
        const llama_moe_offload_count & c = counts[i];
        if (model_layers.count(c.layer) == 0) {
            throw std::runtime_error(format("MoE offload counts: layer %d is not a MoE layer of the model; layer ids are the N of blk.N, the MoE layers are %s",
                    c.layer, model_layers_str.c_str()));
        }
        if (c.expert < 0 || c.expert >= n_expert) {
            throw std::runtime_error(format("MoE offload counts: layer %d: expert %d is out of range, the model has %d experts", c.layer, c.expert, n_expert));
        }
        if (!std::isfinite(c.count) || c.count < 0) {
            throw std::runtime_error(format("MoE offload counts: layer %d, expert %d: count must be a non-negative number", c.layer, c.expert));
        }
        if (!seen.insert({c.layer, c.expert}).second) {
            throw std::runtime_error(format("MoE offload counts: layer %d, expert %d is given twice", c.layer, c.expert));
        }
        auto it = result.find(c.layer);
        if (it == result.end()) {
            it = result.emplace(c.layer, std::vector<double>(n_expert, 0.0)).first;
        }
        it->second[c.expert] = c.count;
    }

    std::string missing;
    for (int32_t il : model_layers) {
        if (result.count(il) == 0) {
            missing += (missing.empty() ? "" : ",") + std::to_string(il);
        }
    }
    if (!missing.empty()) {
        throw std::runtime_error(format("MoE offload counts: the MoE layers %s of the model are missing; layer ids are the N of blk.N", missing.c_str()));
    }

    return result;
}

// floor division of a float by an int, like Python's float // int
static double moe_offload_py_floordiv(double a, double b) {
    const double mod = std::fmod(a, b);
    const double div = (a - mod) / b;
    double res = std::floor(div);
    if (div - res > 0.5) {
        res += 1.0;
    }
    return res;
}

int64_t llama_moe_offload_resolve_n_gpu(
        int32_t gpu_experts, int32_t gpu_experts_per_layer, double gpu_budget_gib, size_t expert_bytes,
        int64_t n_layer, int64_t n_expert, llama_moe_offload_policy & policy) {
    const int n_set = (gpu_experts >= 0) + (gpu_experts_per_layer >= 0) + (gpu_budget_gib >= 0.0);
    if (n_set != 1) {
        throw std::runtime_error("MoE offload: set exactly one of the GPU expert count, the GPU experts per layer and the GPU budget");
    }

    int64_t n_gpu;
    if (gpu_experts_per_layer >= 0) {
        policy = LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER;
        n_gpu  = (int64_t) gpu_experts_per_layer * n_layer;
    } else if (gpu_experts >= 0) {
        n_gpu = gpu_experts;
    } else {
        if (expert_bytes == 0) {
            throw std::runtime_error("MoE offload: the size of an expert is 0");
        }
        n_gpu = (int64_t) moe_offload_py_floordiv(gpu_budget_gib * 1073741824.0, (double) expert_bytes);
    }

    return std::max<int64_t>(0, std::min<int64_t>(n_gpu, n_layer * n_expert));
}

llama_moe_offload_selection_t llama_moe_offload_select(
        const llama_moe_offload_counts_t & counts, int64_t n_gpu, llama_moe_offload_policy policy) {
    llama_moe_offload_selection_t gpu;
    for (const auto & [il, c] : counts) {
        gpu[il] = std::vector<bool>(c.size(), false);
    }
    if (counts.empty()) {
        return gpu;
    }

    if (policy == LLAMA_MOE_OFFLOAD_POLICY_GLOBAL) {
        std::vector<std::tuple<double, int32_t, int32_t>> pairs;
        for (const auto & [il, c] : counts) {
            for (int32_t e = 0; e < (int32_t) c.size(); e++) {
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
        const int64_t n = std::min<int64_t>(n_gpu, (int64_t) pairs.size());
        for (int64_t i = 0; i < n; i++) {
            gpu[std::get<1>(pairs[i])][std::get<2>(pairs[i])] = true;
        }
    } else {
        const int64_t k = n_gpu / (int64_t) counts.size();
        for (const auto & [il, c] : counts) {
            std::vector<int32_t> ranked(c.size());
            for (int32_t e = 0; e < (int32_t) c.size(); e++) {
                ranked[e] = e;
            }
            std::sort(ranked.begin(), ranked.end(), [&c](int32_t a, int32_t b) {
                return c[a] != c[b] ? c[a] > c[b] : a < b;
            });
            for (int64_t i = 0; i < std::min<int64_t>(k, (int64_t) ranked.size()); i++) {
                gpu[il][ranked[i]] = true;
            }
        }
    }
    return gpu;
}

std::vector<llama_moe_offload_run> llama_moe_offload_expert_runs(const std::vector<bool> & gpu, size_t slab) {
    std::vector<llama_moe_offload_run> runs;
    for (size_t e = 0; e < gpu.size(); e++) {
        if (!runs.empty() && runs.back().gpu == gpu[e]) {
            runs.back().end += slab;
        } else {
            runs.push_back({ e*slab, (e + 1)*slab, (bool) gpu[e] });
        }
    }
    return runs;
}

std::vector<llama_moe_offload_run> llama_moe_offload_align_runs(
        const std::vector<llama_moe_offload_run> & runs, size_t total, size_t gran, llama_moe_offload_rounding rounding) {
    if (runs.empty() || gran == 0 || total % gran != 0 || runs.front().begin != 0 || runs.back().end > total) {
        throw std::runtime_error("MoE offload: invalid runs for alignment");
    }
    for (size_t i = 1; i < runs.size(); i++) {
        if (runs[i].begin != runs[i - 1].end || runs[i].end <= runs[i].begin || runs[i].gpu == runs[i - 1].gpu) {
            throw std::runtime_error("MoE offload: runs must be contiguous, not empty and alternate between GPU and CPU");
        }
    }

    std::vector<llama_moe_offload_run> out;
    size_t prev = 0;
    for (size_t i = 0; i < runs.size(); i++) {
        const size_t b = prev;
        size_t e;
        if (i + 1 == runs.size()) {
            e = total;
        } else {
            const bool page_to_this = runs[i].gpu == (rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
            e = page_to_this ? (runs[i].end + gran - 1) / gran * gran : runs[i].end / gran * gran;
            e = std::min(std::max(e, b), total);
        }
        prev = e;
        if (e == b) {
            continue; // shorter than a page after rounding: its bytes go to the neighbours
        }
        if (!out.empty() && out.back().gpu == runs[i].gpu) {
            out.back().end = e;
        } else {
            out.push_back({ b, e, runs[i].gpu });
        }
    }

    size_t pos = 0;
    for (const auto & r : out) {
        GGML_ASSERT(r.begin == pos && r.begin % gran == 0 && r.end % gran == 0 && r.end > r.begin);
        pos = r.end;
    }
    GGML_ASSERT(pos == total);
    return out;
}

llama_moe_offload_backend llama_moe_offload_choose_backend(
        llama_moe_offload_backend requested, size_t slab, const ggml_cuda_placed_info & info, std::string & reason) {
    const bool egm_aligned = info.egm && info.egm_gran > 0 && slab % info.egm_gran == 0;
    const std::string egm_str = info.egm
        ? format("slab %zu B is %sa multiple of the EGM granularity %zu B", slab, egm_aligned ? "" : "not ", info.egm_gran)
        : std::string("EGM is not available");

    switch (requested) {
        case LLAMA_MOE_OFFLOAD_BACKEND_AUTO:
            // on GH200 the GPU reads host memory faster through ATS than through EGM host NUMA chunks
            if (info.numa) {
                reason = format("NUMA placement with %zu B pages is available", info.page_size);
                return LLAMA_MOE_OFFLOAD_BACKEND_NUMA;
            }
            if (egm_aligned) {
                reason = "NUMA placement is not available, " + egm_str;
                return LLAMA_MOE_OFFLOAD_BACKEND_EGM;
            }
            if (info.egm) {
                reason = "NUMA placement is not available, " + egm_str + ": run boundaries rounded to the granularity";
                return LLAMA_MOE_OFFLOAD_BACKEND_EGM;
            }
            throw std::runtime_error(format("MoE offload: no backend is available on device %d (EGM: no, NUMA: no; NUMA needs ATS and a GPU NUMA node)", info.device));
        case LLAMA_MOE_OFFLOAD_BACKEND_EGM:
            if (!info.egm) {
                throw std::runtime_error(format("MoE offload: EGM is not available on device %d", info.device));
            }
            reason = egm_str + (egm_aligned ? "" : ": run boundaries rounded to the granularity");
            return LLAMA_MOE_OFFLOAD_BACKEND_EGM;
        case LLAMA_MOE_OFFLOAD_BACKEND_NUMA:
            if (!info.numa) {
                throw std::runtime_error(format("MoE offload: NUMA placement is not available on device %d (GPU node %d, CPU node %d)",
                        info.device, info.gpu_numa_node, info.cpu_numa_node));
            }
            reason = format("forced, %zu B pages", info.page_size);
            return LLAMA_MOE_OFFLOAD_BACKEND_NUMA;
        case LLAMA_MOE_OFFLOAD_BACKEND_UVM:
            if (!info.uvm) {
                throw std::runtime_error(format("MoE offload: managed memory is not available on device %d", info.device));
            }
            reason = format("forced, advisory placement, %zu B pages", info.page_size);
            return LLAMA_MOE_OFFLOAD_BACKEND_UVM;
    }
    throw std::runtime_error("MoE offload: unknown backend");
}

static ggml_cuda_placed_backend moe_offload_to_ggml(llama_moe_offload_backend backend) {
    switch (backend) {
        case LLAMA_MOE_OFFLOAD_BACKEND_EGM:  return GGML_CUDA_PLACED_EGM;
        case LLAMA_MOE_OFFLOAD_BACKEND_NUMA: return GGML_CUDA_PLACED_NUMA;
        case LLAMA_MOE_OFFLOAD_BACKEND_UVM:  return GGML_CUDA_PLACED_UVM;
        default: GGML_ABORT("invalid backend");
    }
}

struct moe_offload_tensor_log {
    std::string name;
    std::string backend;
    size_t gran;
    size_t req_gpu;
    size_t eff_gpu;
    std::vector<llama_moe_offload_run> runs;
};

static void moe_offload_dump(const char * path, llama_moe_offload_policy policy, int32_t n_expert, size_t expert_bytes, int64_t n_gpu,
        const llama_moe_offload_counts_t & counts, const llama_moe_offload_selection_t & sel, const std::vector<moe_offload_tensor_log> & tensors) {
    FILE * f = fopen(path, "w");
    if (!f) {
        LLAMA_LOG_WARN("%s: cannot write %s\n", __func__, path);
        return;
    }
    fprintf(f, "{\"version\": 1, \"policy\": \"%s\", \"num_experts\": %d, \"expert_bytes\": %zu, \"n_gpu\": %lld,\n \"layers\": {",
            moe_offload_policy_name(policy), n_expert, expert_bytes, (long long) n_gpu);
    bool first = true;
    for (const auto & [il, g] : sel) {
        fprintf(f, "%s\n  \"%d\": {\"gpu\": [", first ? "" : ",", il);
        first = false;
        bool fe = true;
        for (int32_t e = 0; e < (int32_t) g.size(); e++) {
            if (g[e]) { fprintf(f, "%s%d", fe ? "" : ", ", e); fe = false; }
        }
        fprintf(f, "], \"cpu\": [");
        fe = true;
        for (int32_t e = 0; e < (int32_t) g.size(); e++) {
            if (!g[e]) { fprintf(f, "%s%d", fe ? "" : ", ", e); fe = false; }
        }
        double hits = 0.0, all = 0.0;
        const auto & c = counts.at(il);
        for (size_t e = 0; e < c.size(); e++) {
            all += c[e];
            hits += g[e] ? c[e] : 0.0;
        }
        if (all > 0) {
            fprintf(f, "], \"gpu_hit_rate\": %.6f}", hits / all);
        } else {
            fprintf(f, "], \"gpu_hit_rate\": null}");
        }
    }
    fprintf(f, "\n },\n \"tensors\": [");
    first = true;
    for (const auto & t : tensors) {
        fprintf(f, "%s\n  {\"name\": \"%s\", \"backend\": \"%s\", \"gran\": %zu, \"requested_gpu_bytes\": %zu, \"effective_gpu_bytes\": %zu, \"runs\": [",
                first ? "" : ",", t.name.c_str(), t.backend.c_str(), t.gran, t.req_gpu, t.eff_gpu);
        first = false;
        for (size_t i = 0; i < t.runs.size(); i++) {
            fprintf(f, "%s[%zu, %zu, %s]", i ? ", " : "", t.runs[i].begin, t.runs[i].end, t.runs[i].gpu ? "true" : "false");
        }
        fprintf(f, "]}");
    }
    fprintf(f, "\n ]\n}\n");
    fclose(f);
    LLAMA_LOG_INFO("%s: wrote the placement to %s\n", __func__, path);
}

std::map<ggml_context *, std::vector<ggml_backend_buffer_ptr>> llama_moe_offload_apply(
        const llama_model_params & params, const std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context *>> & ctxs, bool no_alloc) {
    std::map<ggml_context *, std::vector<ggml_backend_buffer_ptr>> result;
    if (params.moe_offload_counts == nullptr) {
        return result;
    }
    if (no_alloc) {
        LLAMA_LOG_WARN("%s: MoE offload is not applied without allocation: memory estimates count all GPU experts in device memory\n", __func__);
        return result;
    }

    struct exps_tensor {
        ggml_tensor * t;
        int32_t il;
        ggml_backend_buffer_type_t buft;
        ggml_context * ctx;
    };
    static const std::regex re_exps("^blk\\.(\\d+)\\.ffn_(gate|up|down|gate_up)_exps\\.weight$");

    std::vector<exps_tensor> tensors;
    for (const auto & [buft, ctx] : ctxs) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            std::cmatch m;
            if (std::regex_match(ggml_get_name(t), m, re_exps)) {
                tensors.push_back({ t, (int32_t) std::stoi(m[1].str()), buft, ctx });
            }
        }
    }
    if (tensors.empty()) {
        throw std::runtime_error("MoE offload: the model has no MoE expert tensors (blk.N.ffn_*_exps.weight)");
    }

    const int32_t n_expert = (int32_t) tensors[0].t->ne[2];
    std::set<int32_t> layer_set;
    std::map<int32_t, size_t> layer_bytes;
    for (const auto & te : tensors) {
        if (te.t->ne[2] != n_expert || te.t->ne[3] != 1 || !ggml_is_contiguous(te.t)) {
            throw std::runtime_error(format("MoE offload: tensor %s is not a contiguous [*, *, %d] expert tensor", ggml_get_name(te.t), n_expert));
        }
        layer_set.insert(te.il);
        layer_bytes[te.il] += te.t->nb[2];
    }
    const std::vector<int32_t> moe_layers(layer_set.begin(), layer_set.end());

    size_t sum_bytes = 0;
    for (const auto & [il, b] : layer_bytes) {
        sum_bytes += b;
    }
    const size_t expert_bytes = sum_bytes / layer_bytes.size();

    const llama_moe_offload_counts_t counts = llama_moe_offload_make_counts(params.moe_offload_counts, params.n_moe_offload_counts, moe_layers, n_expert);

    llama_moe_offload_policy policy = params.moe_offload_policy;
    const int64_t n_gpu = llama_moe_offload_resolve_n_gpu(params.moe_offload_gpu_experts, params.moe_offload_gpu_experts_per_layer,
            params.moe_offload_gpu_budget_gib, expert_bytes, (int64_t) moe_layers.size(), n_expert, policy);

    const llama_moe_offload_selection_t sel = llama_moe_offload_select(counts, n_gpu, policy);

    LLAMA_LOG_INFO("%s: MoE offload: %zu MoE layers, %d experts, policy %s, backend %s, rounding %s\n", __func__,
            moe_layers.size(), n_expert, moe_offload_policy_name(policy), moe_offload_backend_name(params.moe_offload_backend),
            moe_offload_rounding_name(params.moe_offload_rounding));
    LLAMA_LOG_INFO("%s: MoE offload: expert size %zu B (mean of all MoE layers), %lld (layer, expert) pairs in device memory\n", __func__,
            expert_bytes, (long long) n_gpu);

    double hits_all = 0.0, total_all = 0.0;
    int64_t n_gpu_used = 0;
    for (const auto & [il, g] : sel) {
        const auto & c = counts.at(il);
        double hits = 0.0, total = 0.0;
        int n_on = 0;
        for (int32_t e = 0; e < n_expert; e++) {
            total += c[e];
            if (g[e]) {
                hits += c[e];
                n_on++;
            }
        }
        hits_all  += hits;
        total_all += total;
        n_gpu_used += n_on;
        const double gib = 1.0 / (1024.0*1024.0*1024.0);
        LLAMA_LOG_INFO("%s: MoE offload: layer %3d: gpu %3d (%6.3f GiB) cpu %3d (%6.3f GiB) hit rate %.4f gpu experts: %s\n", __func__,
                il, n_on, n_on * layer_bytes.at(il) * gib, n_expert - n_on, (n_expert - n_on) * layer_bytes.at(il) * gib,
                total > 0 ? hits / total : 0.0, moe_offload_ids_str(g, true).c_str());
    }
    LLAMA_LOG_INFO("%s: MoE offload: %lld of %lld experts in device memory, weighted GPU hit rate %.4f\n", __func__,
            (long long) n_gpu_used, (long long) (moe_layers.size() * n_expert), total_all > 0 ? hits_all / total_all : 0.0);

    std::set<int32_t> layers_not_gpu;
    std::vector<moe_offload_tensor_log> logs;
    std::map<int, std::pair<size_t, size_t>> dev_bytes; // device -> (device memory, host memory)

    for (const auto & te : tensors) {
        const std::vector<bool> & gpu = sel.at(te.il);
        const int n_on = (int) std::count(gpu.begin(), gpu.end(), true);

        ggml_backend_cuda_placed_info_t         info_fn  = nullptr;
        ggml_backend_cuda_placed_alloc_buffer_t alloc_fn = nullptr;
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(te.buft);
        if (dev) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            info_fn  = (ggml_backend_cuda_placed_info_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_placed_info");
            alloc_fn = (ggml_backend_cuda_placed_alloc_buffer_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_placed_alloc_buffer");
        }
        ggml_cuda_placed_info info = {};
        if (!info_fn || !alloc_fn || !info_fn(te.buft, &info)) {
            layers_not_gpu.insert(te.il);
            continue;
        }
        if (n_on == n_expert) {
            LLAMA_LOG_INFO("%s: MoE offload: %s: all experts in device memory, normal allocation\n", __func__, ggml_get_name(te.t));
            continue;
        }

        const size_t slab = te.t->nb[2];
        std::string reason;
        const llama_moe_offload_backend backend = llama_moe_offload_choose_backend(params.moe_offload_backend, slab, info, reason);
        const size_t gran       = backend == LLAMA_MOE_OFFLOAD_BACKEND_EGM ? info.egm_gran : info.page_size;
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(te.buft, te.t);
        const size_t total      = (alloc_size + gran - 1) / gran * gran;

        const std::vector<llama_moe_offload_run> req  = llama_moe_offload_expert_runs(gpu, slab);
        const std::vector<llama_moe_offload_run> runs = llama_moe_offload_align_runs(req, total, gran, params.moe_offload_rounding);

        const size_t data_bytes = (size_t) n_expert * slab;
        size_t eff_gpu = 0, dev_mem = 0;
        for (const auto & r : runs) {
            if (r.gpu) {
                dev_mem += r.end - r.begin;
                eff_gpu += std::min(r.end, data_bytes) > r.begin ? std::min(r.end, data_bytes) - r.begin : 0;
            }
        }
        int n_rounded = 0;
        for (size_t i = 0; i + 1 < req.size(); i++) {
            n_rounded += req[i].end % gran != 0;
        }

        std::vector<size_t> run_begin;
        std::unique_ptr<bool[]> run_gpu(new bool[runs.size()]);
        for (size_t i = 0; i < runs.size(); i++) {
            run_begin.push_back(runs[i].begin);
            run_gpu[i] = runs[i].gpu;
        }

        ggml_backend_buffer_t buf = alloc_fn(te.buft, moe_offload_to_ggml(backend), total, (int) runs.size(), run_begin.data(), run_gpu.get());
        if (buf == nullptr) {
            throw std::runtime_error(format("MoE offload: failed to allocate the %s buffer of %s (%zu bytes)", moe_offload_backend_name(backend), ggml_get_name(te.t), total));
        }
        ggml_backend_buffer_ptr buf_ptr(buf);
        if (ggml_backend_tensor_alloc(buf, te.t, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(format("MoE offload: failed to place tensor %s", ggml_get_name(te.t)));
        }
        result[te.ctx].push_back(std::move(buf_ptr));

        dev_bytes[info.device].first  += dev_mem;
        dev_bytes[info.device].second += total - dev_mem;

        const size_t req_gpu = (size_t) n_on * slab;
        LLAMA_LOG_INFO("%s: MoE offload: %s: %s (%s); gran %zu B, rounding %s, %d of %zu boundaries rounded, %zu runs, gpu bytes %zu requested %zu (%+lld)\n",
                __func__, ggml_get_name(te.t), moe_offload_backend_name(backend), reason.c_str(), gran, moe_offload_rounding_name(params.moe_offload_rounding),
                n_rounded, req.size() - 1, runs.size(), eff_gpu, req_gpu, (long long) eff_gpu - (long long) req_gpu);

        logs.push_back({ ggml_get_name(te.t), moe_offload_backend_name(backend), gran, req_gpu, eff_gpu, runs });
    }

    for (int32_t il : layers_not_gpu) {
        LLAMA_LOG_WARN("%s: MoE offload: the experts of layer %d are not in a CUDA device buffer, the placement of this layer is not applied\n", __func__, il);
    }
    for (const auto & [device, b] : dev_bytes) {
        LLAMA_LOG_INFO("%s: MoE offload: CUDA%d: placed expert tensors %.3f GiB in device memory, %.3f GiB in host memory\n", __func__,
                device, b.first / 1073741824.0, b.second / 1073741824.0);
    }

    if (const char * path = getenv("LLAMA_MOE_OFFLOAD_DUMP")) {
        moe_offload_dump(path, policy, n_expert, expert_bytes, n_gpu, counts, sel, logs);
    }

    return result;
}
