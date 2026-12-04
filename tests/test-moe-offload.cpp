#include "testing.h"

#include "llama.h"
#include "json.h"

#include "../src/llama-moe-offload.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static llama_moe_offload_params make_params(llama_moe_offload_budget type, double budget,
        llama_moe_offload_policy policy = LLAMA_MOE_OFFLOAD_POLICY_GLOBAL) {
    llama_moe_offload_params p = llama_model_default_params().moe_offload;
    p.budget_type = type;
    p.budget      = budget;
    p.policy      = policy;
    return p;
}

static std::set<int32_t> gpu_set(const llama_moe_placement & pl, int32_t layer) {
    std::set<int32_t> res;
    const auto & g = pl.on_gpu.at(layer);
    for (size_t e = 0; e < g.size(); ++e) {
        if (g[e]) {
            res.insert((int32_t) e);
        }
    }
    return res;
}

template <typename F>
static bool throws(F && f) {
    try {
        f();
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

// layers 0 and 3, 4 experts, expert 2 of layer 3 has no count
static const std::vector<llama_moe_offload_count> counts_a = {
    {0, 0, 10}, {0, 1, 5}, {0, 2, 5}, {0, 3, 0},
    {3, 0, 7},  {3, 1, 10},           {3, 3, 5},
};

static void test_select(testing & t) {
    const std::vector<int32_t> layers = {0, 3};
    const llama_moe_counts counts = llama_moe_offload_validate_counts(counts_a.data(), counts_a.size(), layers, 4);

    t.test("missing_expert_counts_as_zero", [&](testing & t) {
        t.assert_equal(0.0, counts.layers.at(3)[2]);
    });

    t.test("global_ties_by_layer_then_expert", [&](testing & t) {
        // order: (10,L0,e0) (10,L3,e1) (7,L3,e0) (5,L0,e1) (5,L0,e2) (5,L3,e3) ...
        auto b = llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS, 3), 2, 4, 1);
        auto pl = llama_moe_offload_select(counts, b);
        t.assert_true(gpu_set(pl, 0) == std::set<int32_t>{0});
        t.assert_true(gpu_set(pl, 3) == std::set<int32_t>({0, 1}));

        b = llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS, 4), 2, 4, 1);
        pl = llama_moe_offload_select(counts, b);
        t.assert_true(gpu_set(pl, 0) == std::set<int32_t>({0, 1}));
        t.assert_true(gpu_set(pl, 3) == std::set<int32_t>({0, 1}));
    });

    t.test("per_layer", [&](testing & t) {
        auto b = llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS_PER_LAYER, 2), 2, 4, 1);
        t.assert_equal(LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER, b.policy);
        t.assert_equal((int64_t) 4, b.n_gpu);
        auto pl = llama_moe_offload_select(counts, b);
        t.assert_true(gpu_set(pl, 0) == std::set<int32_t>({0, 1}));
        t.assert_true(gpu_set(pl, 3) == std::set<int32_t>({0, 1}));

        // per-layer policy with a total: k = N / L, the rest is unused
        b = llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS, 5, LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER), 2, 4, 1);
        pl = llama_moe_offload_select(counts, b);
        t.assert_equal((size_t) 2, gpu_set(pl, 0).size());
        t.assert_equal((size_t) 2, gpu_set(pl, 3).size());
    });

    t.test("gib_budget", [&](testing & t) {
        // expert = 0.5 GiB, 1.6 GiB -> 3 experts
        auto b = llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_GIB, 1.6), 2, 4, 1ull << 29);
        t.assert_equal((int64_t) 3, b.n_gpu);
    });

    t.test("budget_clamped", [&](testing & t) {
        auto b = llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS, 100), 2, 4, 1);
        t.assert_equal((int64_t) 8, b.n_gpu);
        b = llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS, 0), 2, 4, 1);
        auto pl = llama_moe_offload_select(counts, b);
        t.assert_true(gpu_set(pl, 0).empty() && gpu_set(pl, 3).empty());
    });

    t.test("invalid_budget", [&](testing & t) {
        t.assert_true(throws([] { llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_NONE, 1), 2, 4, 1); }));
        t.assert_true(throws([] { llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS, 1.5), 2, 4, 1); }));
        t.assert_true(throws([] { llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS, -1), 2, 4, 1); }));
        t.assert_true(throws([] { llama_moe_offload_resolve_budget(make_params(LLAMA_MOE_OFFLOAD_BUDGET_GPU_GIB, 1), 2, 4, 0); }));
    });
}

static void test_validate(testing & t) {
    const std::vector<int32_t> layers = {0, 3};
    auto validate = [&](std::vector<llama_moe_offload_count> c) {
        return throws([&] { llama_moe_offload_validate_counts(c.data(), c.size(), layers, 4); });
    };

    t.test("accepts_valid", [&](testing & t) {
        t.assert_true(!validate(counts_a));
    });
    t.test("rejects_unknown_layer", [&](testing & t) {
        auto c = counts_a;
        c.push_back({1, 0, 1});
        t.assert_true(validate(c));
    });
    t.test("rejects_missing_layer", [&](testing & t) {
        t.assert_true(validate({{0, 0, 1}}));
    });
    t.test("rejects_expert_out_of_range", [&](testing & t) {
        auto c = counts_a;
        c.push_back({0, 4, 1});
        t.assert_true(validate(c));
    });
    t.test("rejects_negative_and_nan", [&](testing & t) {
        auto c = counts_a;
        c[0].count = -1;
        t.assert_true(validate(c));
        c[0].count = std::numeric_limits<double>::quiet_NaN();
        t.assert_true(validate(c));
    });
    t.test("rejects_duplicate", [&](testing & t) {
        auto c = counts_a;
        c.push_back({0, 0, 1});
        t.assert_true(validate(c));
    });
}

// checks the invariants of llama_moe_offload_align_runs
static void check_runs(testing & t, const std::vector<bool> & g, size_t slab, size_t data, size_t gran,
        llama_moe_offload_rounding rounding, const llama_moe_runs & r) {
    const size_t n_expert = g.size();
    const size_t mapped = (data + gran - 1) / gran * gran;

    t.assert_equal(mapped, r.mapped_size);
    t.assert_true(!r.runs.empty());
    t.assert_equal((size_t) 0, r.runs.front().begin);
    t.assert_equal(mapped, r.runs.back().end);
    for (size_t i = 0; i < r.runs.size(); ++i) {
        t.assert_true(r.runs[i].begin % gran == 0 && r.runs[i].end % gran == 0 && r.runs[i].end > r.runs[i].begin);
        if (i > 0) {
            t.assert_equal(r.runs[i - 1].end, r.runs[i].begin);
            t.assert_true(r.runs[i - 1].on_device != r.runs[i].on_device);
        }
    }

    auto effective = [&](size_t byte) {
        for (const auto & run : r.runs) {
            if (byte >= run.begin && byte < run.end) {
                return run.on_device;
            }
        }
        GGML_ABORT("byte not covered");
    };
    auto requested = [&](size_t byte) {
        return (bool) g[std::min(byte / slab, n_expert - 1)];
    };

    // a page holds bytes of one placement only -> it keeps that placement
    int32_t n_unaligned = 0;
    for (size_t e = 1; e < n_expert; ++e) {
        if (g[e] != g[e - 1] && (e * slab) % gran != 0) {
            n_unaligned++;
        }
    }
    t.assert_equal(n_unaligned, r.n_unaligned);
    int64_t delta = 0;
    for (size_t p = 0; p < mapped; p += gran) {
        const size_t hi = std::min(p + gran, data);
        bool any_gpu = false, any_cpu = false;
        const size_t e0 = std::min(p / slab, n_expert - 1);
        for (size_t e = e0; e * slab < std::max(hi, p + 1) && e < n_expert; ++e) {
            (g[e] ? any_gpu : any_cpu) = true;
        }
        if (p >= data) {
            any_gpu = g[n_expert - 1];
            any_cpu = !any_gpu;
        }
        const bool eff = effective(p);
        if (any_gpu != any_cpu) {
            t.assert_equal(any_gpu, eff);
        } else {
            // shared page: owner given by the rounding rule
            t.assert_equal(rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP, eff);
        }
        // byte delta within [0, data)
        if (p < data) {
            for (size_t e = e0; e < n_expert && e * slab < hi; ++e) {
                const size_t lo = std::max(p, e * slab);
                const size_t up = e + 1 == n_expert ? hi : std::min(hi, (e + 1) * slab);
                if (up > lo && requested(lo) != eff) {
                    delta += eff ? (int64_t) (up - lo) : -(int64_t) (up - lo);
                }
            }
        }
    }
    t.assert_equal(delta, r.gpu_bytes_delta);
    if (rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP) {
        t.assert_true(r.gpu_bytes_delta >= 0);
    } else {
        t.assert_true(r.gpu_bytes_delta <= 0);
    }
    t.assert_true(std::llabs(r.gpu_bytes_delta) <= (long long) r.n_unaligned * (long long) gran);
}

static void test_align(testing & t) {
    const size_t slab_mxfp4 = 2880ull * 2880 / 32 * 17; // gpt-oss expert slab, not a multiple of 4 KiB or 64 KiB
    const llama_moe_offload_rounding roundings[] = { LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN };

    t.test("unaligned_slab_4k_64k", [&](testing & t) {
        const std::vector<bool> g = { true, false, false, true, true, false, true, false };
        for (size_t gran : { (size_t) 4096, (size_t) 65536 }) {
            for (auto rounding : roundings) {
                const size_t data = g.size() * slab_mxfp4 + 9720;
                const auto r = llama_moe_offload_align_runs(g, slab_mxfp4, data, gran, rounding);
                t.assert_equal((int32_t) 5, r.n_unaligned);
                check_runs(t, g, slab_mxfp4, data, gran, rounding, r);
            }
        }
    });

    t.test("run_shorter_than_page", [&](testing & t) {
        std::vector<bool> g(200, false);
        g[100] = true;
        const size_t slab = 1000, gran = 65536, data = 200 * slab;

        auto r = llama_moe_offload_align_runs(g, slab, data, gran, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN);
        t.assert_equal((size_t) 1, r.runs.size()); // the GPU run collapsed into the host run
        t.assert_true(!r.runs[0].on_device);
        t.assert_equal((int64_t) -1000, r.gpu_bytes_delta);
        check_runs(t, g, slab, data, gran, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN, r);

        r = llama_moe_offload_align_runs(g, slab, data, gran, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
        t.assert_equal((size_t) 3, r.runs.size());
        t.assert_equal((size_t) 65536, r.runs[1].begin);
        t.assert_equal((size_t) 131072, r.runs[1].end);
        check_runs(t, g, slab, data, gran, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP, r);
    });

    t.test("aligned_slab_is_exact", [&](testing & t) {
        const std::vector<bool> g = { false, true, true, false, true };
        const size_t slab = 2u << 20;
        for (auto rounding : roundings) {
            const auto r = llama_moe_offload_align_runs(g, slab, g.size() * slab, slab, rounding);
            t.assert_equal((int32_t) 0, r.n_unaligned);
            t.assert_equal((int64_t) 0, r.gpu_bytes_delta);
            t.assert_equal((size_t) 4, r.runs.size());
            t.assert_equal(slab, r.runs[1].begin);
            t.assert_equal(3 * slab, r.runs[1].end);
        }
    });

    t.test("uniform_placement_single_run", [&](testing & t) {
        for (bool on : { false, true }) {
            const std::vector<bool> g(16, on);
            const auto r = llama_moe_offload_align_runs(g, slab_mxfp4, 16 * slab_mxfp4, 65536, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
            t.assert_equal((size_t) 1, r.runs.size());
            t.assert_equal(on, r.runs[0].on_device);
        }
    });

    t.test("random_patterns", [&](testing & t) {
        std::mt19937 rng(42);
        for (int it = 0; it < 300; ++it) {
            const size_t gran = it % 2 ? 4096 : 65536;
            const size_t n_expert = 1 + rng() % 40;
            const size_t slab = it % 3 == 0 ? 1 + rng() % (2 * gran) : 1 + rng() % (8 * gran); // includes slabs shorter than a page
            const size_t data = n_expert * slab + rng() % 3000;
            std::vector<bool> g(n_expert);
            for (size_t e = 0; e < n_expert; ++e) {
                g[e] = rng() % 2;
            }
            for (auto rounding : roundings) {
                check_runs(t, g, slab, data, gran, rounding, llama_moe_offload_align_runs(g, slab, data, gran, rounding));
            }
        }
    });

    t.test("rejects_bad_layout", [&](testing & t) {
        t.assert_true(throws([] { llama_moe_offload_align_runs({ true, false }, 100, 150, 64, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP); }));
        t.assert_true(throws([] { llama_moe_offload_align_runs({}, 100, 150, 64, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP); }));
    });
}

static void test_backend(testing & t) {
    const size_t mib2 = 2u << 20;
    t.test("auto", [&](testing & t) {
        auto c = llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4 * mib2, mib2, 65536);
        t.assert_equal(GGML_BACKEND_PLACED_NUMA, c.kind);
        c = llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4 * mib2, mib2, 0);
        t.assert_equal(GGML_BACKEND_PLACED_EGM, c.kind);
        t.assert_equal(mib2, c.gran);
        c = llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4406400, mib2, 65536);
        t.assert_equal(GGML_BACKEND_PLACED_NUMA, c.kind);
        t.assert_equal((size_t) 65536, c.gran);
        c = llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4 * mib2, 0, 65536);
        t.assert_equal(GGML_BACKEND_PLACED_NUMA, c.kind);
        t.assert_true(throws([&] { llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4406400, mib2, 0); }));
        t.assert_true(throws([&] { llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_AUTO, 4406400, 0, 0); }));
    });
    t.test("forced", [&](testing & t) {
        t.assert_true(throws([&] { llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_EGM, 4406400, mib2, 65536); }));
        t.assert_true(throws([&] { llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_EGM, mib2, 0, 65536); }));
        t.assert_true(throws([&] { llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_NUMA, mib2, mib2, 0); }));
        t.assert_equal(GGML_BACKEND_PLACED_NUMA, llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_NUMA, mib2, mib2, 65536).kind);
        t.assert_equal(GGML_BACKEND_PLACED_EGM, llama_moe_offload_choose_backend(LLAMA_MOE_OFFLOAD_BACKEND_EGM, mib2, mib2, 65536).kind);
    });
}

// --oracle COUNTS.json --num-experts E (--gpu-experts N | --gpu-experts-per-layer K | --gpu-budget-gib X --expert-bytes B) [--policy P]
// prints {"layers": {"<layer>": [gpu experts]}} for comparison with plan_placement.py; the MoE layers are the layers of the file
static int run_oracle(int argc, char ** argv) {
    std::string path;
    int32_t n_expert = 0;
    uint64_t expert_bytes = 0;
    llama_moe_offload_params p = make_params(LLAMA_MOE_OFFLOAD_BUDGET_NONE, 0);
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--counts")                     { path = v; }
        else if (k == "--num-experts")           { n_expert = std::stoi(v); }
        else if (k == "--expert-bytes")          { expert_bytes = std::stoull(v); }
        else if (k == "--gpu-experts")           { p.budget_type = LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS;           p.budget = std::stod(v); }
        else if (k == "--gpu-experts-per-layer") { p.budget_type = LLAMA_MOE_OFFLOAD_BUDGET_GPU_EXPERTS_PER_LAYER; p.budget = std::stod(v); }
        else if (k == "--gpu-budget-gib")        { p.budget_type = LLAMA_MOE_OFFLOAD_BUDGET_GPU_GIB;               p.budget = std::stod(v); }
        else if (k == "--policy")                { p.policy = v == "per-layer" ? LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER : LLAMA_MOE_OFFLOAD_POLICY_GLOBAL; }
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    const common_json root = common_json::parse(ss.str());
    std::vector<llama_moe_offload_count> counts;
    std::set<int32_t> layer_set;
    for (const auto & [lk, experts] : root.items()) {
        layer_set.insert(std::stoi(lk));
        for (const auto & [ek, c] : experts.items()) {
            counts.push_back({ std::stoi(lk), std::stoi(ek), c.get<double>() });
        }
    }
    const std::vector<int32_t> layers(layer_set.begin(), layer_set.end());
    const auto vc = llama_moe_offload_validate_counts(counts.data(), counts.size(), layers, n_expert);
    const auto b  = llama_moe_offload_resolve_budget(p, layers.size(), n_expert, expert_bytes);
    const auto pl = llama_moe_offload_select(vc, b);

    printf("{\"layers\": {");
    bool first_layer = true;
    for (const auto & [il, g] : pl.on_gpu) {
        printf("%s\"%d\": [", first_layer ? "" : ", ", il);
        first_layer = false;
        bool first = true;
        for (size_t e = 0; e < g.size(); ++e) {
            if (g[e]) {
                printf("%s%zu", first ? "" : ", ", e);
                first = false;
            }
        }
        printf("]");
    }
    printf("}}\n");
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--oracle") == 0) {
        return run_oracle(argc, argv);
    }

    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("select",   test_select);
    t.test("validate", test_validate);
    t.test("align",    test_align);
    t.test("backend",  test_backend);

    return t.summary();
}
