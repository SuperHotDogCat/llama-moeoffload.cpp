// tests of the MoE offload placement: expert selection, run alignment and backend choice
// with arguments, writes the selection for a counts file, to compare with moe_offload/plan_placement.py:
//   test-moe-offload COUNTS.json --num-experts E (--gpu-experts N | --gpu-experts-per-layer K | --gpu-budget-gib X --expert-bytes B) [--policy global|per-layer] -o OUT.json

#include "common.h"
#include "llama-moe-offload.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); n_fail++; } } while (0)

static bool throws(const std::function<void()> & f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

static void test_select() {
    llama_moe_offload_counts_t counts = {
        { 0, { 5, 5, 1, 0 } },
        { 2, { 5, 0, 0, 9 } },
    };
    // global: (9, L2, E3), (5, L0, E0), (5, L0, E1), (5, L2, E0), ...
    auto g = llama_moe_offload_select(counts, 3, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL);
    CHECK((g[0] == std::vector<bool>{ true, true, false, false }));
    CHECK((g[2] == std::vector<bool>{ false, false, false, true }));

    g = llama_moe_offload_select(counts, 4, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL);
    CHECK((g[2] == std::vector<bool>{ true, false, false, true }));

    // per-layer: k = 5 / 2 = 2
    auto p = llama_moe_offload_select(counts, 5, LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER);
    CHECK((p[0] == std::vector<bool>{ true, true, false, false }));
    CHECK((p[2] == std::vector<bool>{ true, false, false, true }));

    // all zero counts: lowest ids first
    llama_moe_offload_counts_t zero = { { 1, { 0, 0, 0 } }, { 3, { 0, 0, 0 } } };
    auto z = llama_moe_offload_select(zero, 4, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL);
    CHECK((z[1] == std::vector<bool>{ true, true, true }));
    CHECK((z[3] == std::vector<bool>{ true, false, false }));

    auto none = llama_moe_offload_select(counts, 0, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL);
    CHECK((none[0] == std::vector<bool>(4, false)));
}

static void test_resolve() {
    llama_moe_offload_policy policy = LLAMA_MOE_OFFLOAD_POLICY_GLOBAL;
    CHECK(llama_moe_offload_resolve_n_gpu(10, -1, -1.0, 100, 36, 128, policy) == 10);
    CHECK(policy == LLAMA_MOE_OFFLOAD_POLICY_GLOBAL);
    CHECK(llama_moe_offload_resolve_n_gpu(-1, 3, -1.0, 100, 36, 128, policy) == 108);
    CHECK(policy == LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER);
    policy = LLAMA_MOE_OFFLOAD_POLICY_GLOBAL;
    // gpt-oss-120b: 3 x 4406400 B per expert
    CHECK(llama_moe_offload_resolve_n_gpu(-1, -1, 1.0, 13219200, 36, 128, policy) == 81);
    CHECK(llama_moe_offload_resolve_n_gpu(-1, -1, 40.0, 13219200, 36, 128, policy) == 3249);
    CHECK(llama_moe_offload_resolve_n_gpu(100000, -1, -1.0, 100, 36, 128, policy) == 36 * 128);
    CHECK(throws([&] { llama_moe_offload_resolve_n_gpu(-1, -1, -1.0, 100, 36, 128, policy); }));
    CHECK(throws([&] { llama_moe_offload_resolve_n_gpu(1, 1, -1.0, 100, 36, 128, policy); }));
}

static void test_make_counts() {
    const std::vector<int32_t> layers = { 1, 2 };
    std::vector<llama_moe_offload_count> ok = { { 1, 0, 3.0 }, { 2, 3, 1.5 } };
    auto c = llama_moe_offload_make_counts(ok.data(), ok.size(), layers, 4);
    CHECK((c[1] == std::vector<double>{ 3.0, 0, 0, 0 }));
    CHECK((c[2] == std::vector<double>{ 0, 0, 0, 1.5 }));

    std::vector<llama_moe_offload_count> bad_layer = { { 1, 0, 1 }, { 2, 0, 1 }, { 0, 0, 1 } };
    CHECK(throws([&] { llama_moe_offload_make_counts(bad_layer.data(), bad_layer.size(), layers, 4); }));
    std::vector<llama_moe_offload_count> bad_expert = { { 1, 4, 1 }, { 2, 0, 1 } };
    CHECK(throws([&] { llama_moe_offload_make_counts(bad_expert.data(), bad_expert.size(), layers, 4); }));
    std::vector<llama_moe_offload_count> negative = { { 1, 0, -1 }, { 2, 0, 1 } };
    CHECK(throws([&] { llama_moe_offload_make_counts(negative.data(), negative.size(), layers, 4); }));
    std::vector<llama_moe_offload_count> missing = { { 1, 0, 1 } };
    CHECK(throws([&] { llama_moe_offload_make_counts(missing.data(), missing.size(), layers, 4); }));
    std::vector<llama_moe_offload_count> dup = { { 1, 0, 1 }, { 1, 0, 2 }, { 2, 0, 1 } };
    CHECK(throws([&] { llama_moe_offload_make_counts(dup.data(), dup.size(), layers, 4); }));
}

static void check_aligned(const std::vector<llama_moe_offload_run> & runs, size_t total, size_t gran) {
    size_t pos = 0;
    for (size_t i = 0; i < runs.size(); i++) {
        CHECK(runs[i].begin == pos);
        CHECK(runs[i].begin % gran == 0 && runs[i].end % gran == 0);
        CHECK(runs[i].end > runs[i].begin);
        if (i > 0) {
            CHECK(runs[i].gpu != runs[i - 1].gpu);
        }
        pos = runs[i].end;
    }
    CHECK(pos == total);
}

static bool byte_gpu(const std::vector<llama_moe_offload_run> & runs, size_t x) {
    for (const auto & r : runs) {
        if (x >= r.begin && x < r.end) {
            return r.gpu;
        }
    }
    return false;
}

static void test_align() {
    using R = std::vector<llama_moe_offload_run>;

    // slab 6000, 4 KiB pages, G C G
    {
        const auto req = llama_moe_offload_expert_runs({ true, false, true }, 6000);
        CHECK(req.size() == 3 && req[1].begin == 6000 && req[1].end == 12000 && !req[1].gpu);
        // gpu-up: both pages of the CPU expert hold GPU bytes, so it collapses
        R up = llama_moe_offload_align_runs(req, 20480, 4096, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
        CHECK(up.size() == 1 && up[0].gpu && up[0].end == 20480);
        R down = llama_moe_offload_align_runs(req, 20480, 4096, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN);
        CHECK(down.size() == 3);
        CHECK(down[0].end == 4096 && down[1].end == 12288 && down[2].end == 20480);
        check_aligned(down, 20480, 4096);
    }

    // a GPU run shorter than a page
    {
        std::vector<bool> g(10, false);
        g[1] = true;
        const auto req = llama_moe_offload_expert_runs(g, 1000);
        R up = llama_moe_offload_align_runs(req, 12288, 4096, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
        CHECK(up.size() == 2 && up[0].gpu && up[0].end == 4096 && !up[1].gpu);
        R down = llama_moe_offload_align_runs(req, 12288, 4096, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN);
        CHECK(down.size() == 1 && !down[0].gpu);
    }

    // already aligned: both rules give the requested runs
    {
        const auto req = llama_moe_offload_expert_runs({ false, true, true, false }, 65536);
        R up   = llama_moe_offload_align_runs(req, 4*65536, 65536, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
        R down = llama_moe_offload_align_runs(req, 4*65536, 65536, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN);
        CHECK(up.size() == 3 && down.size() == 3);
        for (size_t i = 0; i < 3; i++) {
            CHECK(up[i].begin == req[i].begin && up[i].end == req[i].end && up[i].gpu == req[i].gpu);
            CHECK(down[i].begin == req[i].begin && down[i].end == req[i].end);
        }
    }

    // random placements with the gpt-oss-120b slab and other sizes, 4 KiB / 64 KiB pages and 2 MiB EGM groups
    std::mt19937 rng(42);
    const size_t slabs[] = { 4406400, 6000, 1000, 2*1024*1024, 65536*3 + 17 };
    const size_t grans[] = { 4096, 65536, 2*1024*1024 };
    for (size_t slab : slabs) {
        for (size_t gran : grans) {
            for (int it = 0; it < 50; it++) {
                const int n_expert = 1 + (int) (rng() % 128);
                std::vector<bool> g(n_expert);
                for (int e = 0; e < n_expert; e++) {
                    g[e] = rng() % 3 == 0;
                }
                const size_t data  = (size_t) n_expert * slab;
                const size_t alloc = data + (rng() % 2) * 102; // row padding
                const size_t total = (alloc + gran - 1) / gran * gran;
                const auto req = llama_moe_offload_expert_runs(g, slab);
                const size_t n_boundaries = req.size() - 1;
                size_t req_gpu = 0;
                for (const auto & r : req) {
                    req_gpu += r.gpu ? r.end - r.begin : 0;
                }
                for (auto rounding : { LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN }) {
                    const R runs = llama_moe_offload_align_runs(req, total, gran, rounding);
                    check_aligned(runs, total, gran);
                    size_t eff_gpu = 0;
                    for (const auto & r : runs) {
                        if (r.gpu) {
                            eff_gpu += std::min(r.end, data) > r.begin ? std::min(r.end, data) - r.begin : 0;
                        }
                    }
                    // check bytes at the edges and the middle of each requested run
                    for (const auto & r : req) {
                        for (size_t x : { r.begin, r.end - 1, (r.begin + r.end) / 2 }) {
                            const bool eff = byte_gpu(runs, x);
                            if (rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP) {
                                CHECK(!r.gpu || eff);       // every hot byte is in device memory
                            } else {
                                CHECK(r.gpu || !eff);       // no cold byte is in device memory
                            }
                        }
                    }
                    if (rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP) {
                        CHECK(eff_gpu >= req_gpu);
                        CHECK(eff_gpu - req_gpu <= n_boundaries * gran);
                    } else {
                        CHECK(eff_gpu <= req_gpu);
                        CHECK(req_gpu - eff_gpu <= n_boundaries * gran);
                    }
                    if (slab % gran == 0) {
                        CHECK(eff_gpu == req_gpu);
                    }
                }
            }
        }
    }

    CHECK(throws([] { llama_moe_offload_align_runs({ { 0, 100, true } }, 4000, 4096, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP); }));
    CHECK(throws([] { llama_moe_offload_align_runs({ { 0, 100, true }, { 100, 200, true } }, 4096, 4096, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP); }));
}

static void test_backend() {
    ggml_cuda_placed_info info = {};
    info.egm = true;
    info.numa = true;
    info.uvm = true;
    info.egm_gran = 2*1024*1024;
    info.page_size = 65536;
    std::string reason;
    CHECK(llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4*1024*1024, info, reason) == LLAMA_MOE_OFFLOAD_BACKEND_NUMA);
    CHECK(llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4406400, info, reason) == LLAMA_MOE_OFFLOAD_BACKEND_NUMA);
    CHECK(llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_EGM, 4406400, info, reason) == LLAMA_MOE_OFFLOAD_BACKEND_EGM);
    info.numa = false;
    CHECK(llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4*1024*1024, info, reason) == LLAMA_MOE_OFFLOAD_BACKEND_EGM);
    CHECK(llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4406400, info, reason) == LLAMA_MOE_OFFLOAD_BACKEND_EGM);
    CHECK(throws([&] { llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_NUMA, 4406400, info, reason); }));
    info.egm = false;
    CHECK(throws([&] { llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4406400, info, reason); }));
    info.numa = true;
    CHECK(llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4*1024*1024, info, reason) == LLAMA_MOE_OFFLOAD_BACKEND_NUMA);
    CHECK(throws([&] { llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_EGM, 4*1024*1024, info, reason); }));
}

static int oracle_mode(int argc, char ** argv) {
    std::string counts_path, out_path;
    int32_t n_expert = -1, gpu_experts = -1, per_layer = -1;
    double budget = -1.0;
    size_t expert_bytes = 0;
    llama_moe_offload_policy policy = LLAMA_MOE_OFFLOAD_POLICY_GLOBAL;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", a.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if      (a == "--num-experts")           { n_expert = std::stoi(next()); }
        else if (a == "--gpu-experts")           { gpu_experts = std::stoi(next()); }
        else if (a == "--gpu-experts-per-layer") { per_layer = std::stoi(next()); }
        else if (a == "--gpu-budget-gib")        { budget = std::stod(next()); }
        else if (a == "--expert-bytes")          { expert_bytes = std::stoull(next()); }
        else if (a == "--policy")                { policy = next() == "per-layer" ? LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER : LLAMA_MOE_OFFLOAD_POLICY_GLOBAL; }
        else if (a == "-o")                      { out_path = next(); }
        else                                     { counts_path = a; }
    }

    const auto list = common_moe_offload_load_counts(counts_path);
    std::set<int32_t> layer_set;
    for (const auto & c : list) {
        layer_set.insert(c.layer);
    }
    const std::vector<int32_t> layers(layer_set.begin(), layer_set.end());
    const auto counts = llama_moe_offload_make_counts(list.data(), list.size(), layers, n_expert);
    const int64_t n_gpu = llama_moe_offload_resolve_n_gpu(gpu_experts, per_layer, budget, expert_bytes, (int64_t) layers.size(), n_expert, policy);
    const auto sel = llama_moe_offload_select(counts, n_gpu, policy);

    FILE * f = fopen(out_path.c_str(), "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", out_path.c_str());
        return 1;
    }
    fprintf(f, "{\"policy\": \"%s\", \"n_gpu\": %lld, \"layers\": {", policy == LLAMA_MOE_OFFLOAD_POLICY_GLOBAL ? "global" : "per-layer", (long long) n_gpu);
    bool first = true;
    for (const auto & [il, g] : sel) {
        fprintf(f, "%s\"%d\": {\"gpu\": [", first ? "" : ", ", il);
        first = false;
        bool fe = true;
        for (size_t e = 0; e < g.size(); e++) {
            if (g[e]) { fprintf(f, "%s%zu", fe ? "" : ", ", e); fe = false; }
        }
        fprintf(f, "]}");
    }
    fprintf(f, "}}\n");
    fclose(f);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        return oracle_mode(argc, argv);
    }

    test_select();
    test_resolve();
    test_make_counts();
    test_align();
    test_backend();

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("all MoE offload tests passed\n");
    return 0;
}
