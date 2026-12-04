#pragma once

// page layout of a MoE expert tensor with mixed GPU/CPU placement
// pure C++ without CUDA, so it can be tested on any machine

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

struct ggml_cuda_moe_run {
    size_t begin;
    size_t end;
    bool   gpu;
};

// maximal runs of experts with the same placement
// expert e is [e*slab, (e+1)*slab), the last run also holds the tail padding up to total
static inline std::vector<ggml_cuda_moe_run> ggml_cuda_moe_expert_runs(const bool * on_gpu, int64_t n_expert, size_t slab, size_t total) {
    if (n_expert <= 0 || (size_t) n_expert * slab > total) {
        throw std::invalid_argument("ggml_cuda_moe_expert_runs: bad expert layout");
    }
    std::vector<ggml_cuda_moe_run> runs;
    for (int64_t e = 0; e < n_expert; ++e) {
        const size_t end = (size_t) (e + 1) * slab;
        if (!runs.empty() && runs.back().gpu == on_gpu[e]) {
            runs.back().end = end;
        } else {
            runs.push_back({ (size_t) e * slab, end, on_gpu[e] });
        }
    }
    runs.back().end = total;
    return runs;
}

struct ggml_cuda_moe_layout {
    std::vector<ggml_cuda_moe_run> runs; // page-aligned, contiguous, no empty runs, cover [0, mapped)
    size_t mapped              = 0;      // total rounded up to a page
    size_t gpu_bytes_requested = 0;      // GPU bytes in [0, total) before rounding
    size_t gpu_bytes_effective = 0;      // GPU bytes in [0, total) after rounding
    int    n_boundaries        = 0;      // GPU/CPU boundaries before rounding
    int    n_boundaries_moved  = 0;      // boundaries that were not on a page boundary
};

static inline size_t ggml_cuda_moe_align_down(size_t x, size_t a) { return x / a * a; }
static inline size_t ggml_cuda_moe_align_up  (size_t x, size_t a) { return (x + a - 1) / a * a; }

// snap each GPU/CPU boundary to a page boundary
// gpu_up: a page with bytes of both placements goes to the GPU, else to the CPU
// a run that becomes empty is merged into its neighbours
static inline ggml_cuda_moe_layout ggml_cuda_moe_snap_runs(const std::vector<ggml_cuda_moe_run> & runs, size_t total, size_t page, bool gpu_up) {
    if (page == 0 || runs.empty() || runs.front().begin != 0 || runs.back().end != total) {
        throw std::invalid_argument("ggml_cuda_moe_snap_runs: bad input");
    }

    ggml_cuda_moe_layout res;
    res.mapped = ggml_cuda_moe_align_up(total, page);

    const size_t n = runs.size();
    size_t prev_end = 0;
    for (size_t i = 0; i < n; ++i) {
        if (runs[i].gpu) {
            res.gpu_bytes_requested += runs[i].end - runs[i].begin;
        }

        const size_t b = prev_end;
        size_t e;
        if (i == n - 1) {
            e = res.mapped;
        } else {
            res.n_boundaries++;
            if (runs[i].end % page != 0) {
                res.n_boundaries_moved++;
            }
            const bool page_to_this_run = runs[i].gpu == gpu_up;
            e = page_to_this_run ? ggml_cuda_moe_align_up(runs[i].end, page) : ggml_cuda_moe_align_down(runs[i].end, page);
            if (e < b) {
                e = b;
            }
        }
        prev_end = e;
        if (e == b) {
            continue;
        }
        if (!res.runs.empty() && res.runs.back().gpu == runs[i].gpu) {
            res.runs.back().end = e;
        } else {
            res.runs.push_back({ b, e, runs[i].gpu });
        }
    }

    size_t pos = 0;
    for (const auto & r : res.runs) {
        if (r.begin != pos || r.begin % page != 0 || (r.end - r.begin) % page != 0 || r.end <= r.begin) {
            throw std::logic_error("ggml_cuda_moe_snap_runs: runs are not aligned or not contiguous");
        }
        pos = r.end;
        if (r.gpu && r.begin < total) {
            res.gpu_bytes_effective += (r.end < total ? r.end : total) - r.begin;
        }
    }
    if (pos != res.mapped) {
        throw std::logic_error("ggml_cuda_moe_snap_runs: runs do not cover the mapping");
    }
    return res;
}
