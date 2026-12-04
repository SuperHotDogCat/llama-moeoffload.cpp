// tests for MoE expert offload: placement selection, counts validation and page layout
// expected placements come from the reference script plan_placement.py on the same counts

#include "../src/llama-moe-offload.h"
#include "../src/llama-hparams.h"
#include "../ggml/src/ggml-cuda/moe-offload-layout.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static int n_failed = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); n_failed++; } } while (0)

static bool throws(const std::function<void()> & fn, const char * expected = nullptr) {
    try {
        fn();
    } catch (const std::exception & e) {
        if (expected && std::string(e.what()).find(expected) == std::string::npos) {
            fprintf(stderr, "unexpected message: %s (expected '%s')\n", e.what(), expected);
            return false;
        }
        return true;
    }
    return false;
}

// layers 1, 2, 4 of 8 experts; missing experts count as 0
static const std::map<int, std::map<int, double>> golden_counts = {
    { 1, { {0, 50}, {1, 3}, {2, 50}, {3, 0}, {4, 7}, {5, 12}, {7, 1} } },
    { 2, { {0, 5}, {1, 5}, {2, 5}, {3, 5}, {4, 40}, {5, 2}, {6, 9}, {7, 9} } },
    { 4, { {0, 100}, {3, 12}, {6, 12}, {7, 0.5} } },
};
static const int golden_n_expert = 8;

static std::vector<std::vector<double>> golden_rows() {
    std::vector<std::vector<double>> rows;
    for (const auto & [il, row] : golden_counts) {
        std::vector<double> r(golden_n_expert, 0.0);
        for (const auto & [e, c] : row) {
            r[e] = c;
        }
        rows.push_back(r);
    }
    return rows;
}

static std::vector<std::set<int>> to_sets(const std::vector<std::vector<bool>> & sel) {
    std::vector<std::set<int>> res;
    for (const auto & row : sel) {
        std::set<int> s;
        for (size_t e = 0; e < row.size(); ++e) {
            if (row[e]) {
                s.insert((int) e);
            }
        }
        res.push_back(s);
    }
    return res;
}

static llama_moe_offload_params make_params(int64_t n, int32_t k, double gib, llama_moe_offload_policy policy) {
    llama_moe_offload_params p = {};
    p.gpu_experts           = n;
    p.gpu_experts_per_layer = k;
    p.gpu_budget_gib        = gib;
    p.policy                = policy;
    return p;
}

static void test_select() {
    const auto rows = golden_rows();
    using sets = std::vector<std::set<int>>;

    // python3 plan_placement.py golden_counts.json --num-experts 8 <budget> [--policy per-layer]
    CHECK(to_sets(llama_moe_offload_select(rows,   7, false)) == (sets{ {0, 2, 5}, {4}, {0, 3, 6} }));
    CHECK(to_sets(llama_moe_offload_select(rows,   5, false)) == (sets{ {0, 2, 5}, {4}, {0} }));
    CHECK(to_sets(llama_moe_offload_select(rows,   6, false)) == (sets{ {0, 2, 5}, {4}, {0, 3} }));
    CHECK(to_sets(llama_moe_offload_select(rows,   0, false)) == (sets{ {}, {}, {} }));
    CHECK(to_sets(llama_moe_offload_select(rows, 100, false)) == (sets{ {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7} }));
    CHECK(to_sets(llama_moe_offload_select(rows,   7, true))  == (sets{ {0, 2}, {4, 6}, {0, 3} }));
    CHECK(to_sets(llama_moe_offload_select(rows,   9, true))  == (sets{ {0, 2, 5}, {4, 6, 7}, {0, 3, 6} }));

    // budget conversion
    bool per_layer = false;
    CHECK(llama_moe_offload_n_gpu(make_params(7, -1, -1.0, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL), 3, 4096, per_layer) == 7 && !per_layer);
    CHECK(llama_moe_offload_n_gpu(make_params(-1, 3, -1.0, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL), 3, 4096, per_layer) == 9 && per_layer);
    // --gpu-budget-gib 0.0000305 --expert-bytes 4096 -> 7
    CHECK(llama_moe_offload_n_gpu(make_params(-1, -1, 0.0000305, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL), 3, 4096, per_layer) == 7 && !per_layer);
    CHECK(throws([&] { llama_moe_offload_n_gpu(make_params(7, 3, -1.0, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL), 3, 4096, per_layer); }));
    CHECK(throws([&] { llama_moe_offload_n_gpu(make_params(-1, -1, -1.0, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL), 3, 4096, per_layer); }));
}

// a model with MoE layers moe_layers and n_expert experts, its expert tensors on the CPU
struct fake_model {
    ggml_context * ctx = nullptr;
    llama_hparams hparams = {};
    std::vector<ggml_tensor *> tensors;

    fake_model(const std::vector<int> & moe_layers, int n_expert, int n_layer_all, int n_layer_nextn = 0) {
        ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        hparams.n_expert      = n_expert;
        hparams.n_layer_all   = n_layer_all;
        hparams.n_layer_nextn = n_layer_nextn;
        for (int il : moe_layers) {
            for (const char * name : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
                ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 64, 32, n_expert);
                ggml_format_name(t, "blk.%d.%s.weight", il, name);
                tensors.push_back(t);
            }
        }
    }
    ~fake_model() { ggml_free(ctx); }

    void register_tensors(llama_moe_offload & mo) {
        ggml_backend_buffer_type_t cpu = ggml_backend_cpu_buffer_type();
        for (ggml_tensor * t : tensors) {
            int il = -1;
            sscanf(t->name, "blk.%d.", &il);
            const std::string name = t->name;
            const llm_tensor type = name.find("gate") != std::string::npos ? LLM_TENSOR_FFN_GATE_EXPS :
                                    name.find("up")   != std::string::npos ? LLM_TENSOR_FFN_UP_EXPS : LLM_TENSOR_FFN_DOWN_EXPS;
            CHECK(mo.on_tensor(type, il, t, cpu) == cpu);
        }
        // not an expert tensor
        CHECK(mo.on_tensor(LLM_TENSOR_FFN_GATE_INP, 1, tensors[0], cpu) == cpu);
    }
};

struct counts_table {
    std::vector<int32_t> layer_ids;
    std::vector<double>  counts;
    int32_t n_experts = 0;

    explicit counts_table(const std::map<int, std::map<int, double>> & c) {
        for (const auto & [il, row] : c) {
            for (const auto & [e, v] : row) {
                n_experts = std::max(n_experts, e + 1);
            }
        }
        for (const auto & [il, row] : c) {
            layer_ids.push_back(il);
            std::vector<double> r(n_experts, 0.0);
            for (const auto & [e, v] : row) {
                r[e] = v;
            }
            counts.insert(counts.end(), r.begin(), r.end());
        }
    }

    llama_moe_offload_params params(int64_t n_gpu) const {
        llama_moe_offload_params p = make_params(n_gpu, -1, -1.0, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL);
        p.n_layers  = (int32_t) layer_ids.size();
        p.n_experts = n_experts;
        p.layer_ids = layer_ids.data();
        p.counts    = counts.data();
        return p;
    }
};

static void test_plan() {
    const counts_table golden(golden_counts);

    // layers 0 and 3 are dense, so the file uses block indices 1, 2, 4
    {
        fake_model model({1, 2, 4}, golden_n_expert, 5);
        llama_moe_offload mo(golden.params(7));
        model.register_tensors(mo);
        mo.plan(model.hparams, true);

        std::map<int, std::set<int>> got;
        for (ggml_tensor * t : model.tensors) {
            bool on_gpu[golden_n_expert];
            CHECK(mo.placement(t, on_gpu));
            int il = -1;
            sscanf(t->name, "blk.%d.", &il);
            std::set<int> s;
            for (int e = 0; e < golden_n_expert; ++e) {
                if (on_gpu[e]) {
                    s.insert(e);
                }
            }
            if (got.count(il)) {
                CHECK(got[il] == s); // all tensors of a layer get the same placement
            }
            got[il] = s;
        }
        CHECK(got == (std::map<int, std::set<int>>{ {1, {0, 2, 5}}, {2, {4}}, {4, {0, 3, 6}} }));

        ggml_tensor * other = ggml_new_tensor_3d(model.ctx, GGML_TYPE_F16, 64, 32, golden_n_expert);
        ggml_set_name(other, "blk.1.ffn_gate_inp.weight");
        bool tmp[golden_n_expert];
        CHECK(!mo.placement(other, tmp));
    }

    // file numbered by MoE layer index (0, 1, 2) instead of block index: layer 0 is not a MoE layer
    {
        fake_model model({1, 2, 3}, golden_n_expert, 4);
        const counts_table wrong({ {0, {{0, 1}}}, {1, {{0, 1}}}, {2, {{0, 1}}} });
        llama_moe_offload mo(wrong.params(3));
        model.register_tensors(mo);
        CHECK(throws([&] { mo.plan(model.hparams, false); }, "layer 0 is not a MoE layer"));
    }

    // MoE layer missing from the file
    {
        fake_model model({1, 2, 4, 5}, golden_n_expert, 6);
        llama_moe_offload mo(golden.params(7));
        model.register_tensors(mo);
        CHECK(throws([&] { mo.plan(model.hparams, false); }, "no counts for MoE layer 5"));
    }

    // a missing MTP layer is allowed and goes to the CPU
    {
        fake_model model({1, 2, 4, 5}, golden_n_expert, 6, 1);
        llama_moe_offload mo(golden.params(7));
        model.register_tensors(mo);
        mo.plan(model.hparams, false);
        bool on_gpu[golden_n_expert];
        CHECK(mo.placement(model.tensors.back(), on_gpu));
        bool any = false;
        for (bool b : on_gpu) {
            any = any || b;
        }
        CHECK(!any);
    }

    // expert id >= n_expert
    {
        fake_model model({1, 2, 4}, 4, 5);
        llama_moe_offload mo(golden.params(3));
        model.register_tensors(mo);
        CHECK(throws([&] { mo.plan(model.hparams, false); }, "expert id"));
    }

    // negative count
    {
        const counts_table bad({ {1, {{0, -1}}} });
        CHECK(throws([&] { llama_moe_offload mo(bad.params(1)); }, "non-negative"));
    }
}

static void write_file(const std::string & path, const std::string & text) {
    FILE * f = fopen(path.c_str(), "w");
    fputs(text.c_str(), f);
    fclose(f);
}

static void test_counts_file() {
    const std::string path = "test-moe-offload-counts.json";

    common_params_moe_offload mo;
    mo.counts_path = path;
    mo.gpu_experts = 3;

    write_file(path, R"({"1": {"0": 50, "2": 1.5}, "4": {"7": 3}})");
    common_moe_offload_load(mo);
    CHECK(mo.n_experts == 8);
    CHECK((mo.layer_ids == std::vector<int32_t>{1, 4}));
    CHECK(mo.counts.size() == 16 && mo.counts[0] == 50 && mo.counts[2] == 1.5 && mo.counts[8 + 7] == 3 && mo.counts[1] == 0);

    write_file(path, R"({"1": {"0": -1}})");
    CHECK(throws([&] { common_moe_offload_load(mo); }, "non-negative"));
    write_file(path, R"({"blk.1": {"0": 1}})");
    CHECK(throws([&] { common_moe_offload_load(mo); }, "layer id"));
    write_file(path, R"({"1": {"x": 1}})");
    CHECK(throws([&] { common_moe_offload_load(mo); }, "expert id"));
    write_file(path, R"({"1": [1, 2]})");
    CHECK(throws([&] { common_moe_offload_load(mo); }, "expected an object"));
    write_file(path, R"({"1": {"0": 1})");
    CHECK(throws([&] { common_moe_offload_load(mo); }, "invalid JSON"));

    write_file(path, R"({"1": {"0": 1}})");
    mo.gpu_budget_gib = 1.0;
    CHECK(throws([&] { common_moe_offload_load(mo); }, "exactly one"));

    common_params_moe_offload no_counts;
    no_counts.gpu_experts = 1;
    CHECK(throws([&] { common_moe_offload_load(no_counts); }, "need --moe-offload-counts"));

    common_params_moe_offload off;
    common_moe_offload_load(off);
    CHECK(off.layer_ids.empty());

    std::remove(path.c_str());
}

static ggml_cuda_moe_layout layout(const std::vector<bool> & on_gpu, size_t slab, size_t total, size_t page, bool gpu_up) {
    std::unique_ptr<bool[]> g(new bool[on_gpu.size()]);
    std::copy(on_gpu.begin(), on_gpu.end(), g.get());
    return ggml_cuda_moe_snap_runs(ggml_cuda_moe_expert_runs(g.get(), (int64_t) on_gpu.size(), slab, total), total, page, gpu_up);
}

static bool run_eq(const ggml_cuda_moe_run & r, size_t b, size_t e, bool gpu) {
    return r.begin == b && r.end == e && r.gpu == gpu;
}

static void test_layout() {
    // gpt-oss MXFP4 expert slab, 64 KiB pages: GPU, CPU, CPU, GPU
    {
        const size_t S = 4406400;
        const size_t P = 65536;
        const auto up = layout({true, false, false, true}, S, 4 * S, P, true);
        CHECK(up.runs.size() == 3);
        CHECK(run_eq(up.runs[0], 0,        68 * P,  true));
        CHECK(run_eq(up.runs[1], 68 * P,  201 * P,  false));
        CHECK(run_eq(up.runs[2], 201 * P, 269 * P,  true));
        CHECK(up.mapped == 269 * P);
        CHECK(up.gpu_bytes_requested == 2 * S);
        CHECK(up.gpu_bytes_effective == 68 * P + (4 * S - 201 * P));
        CHECK(up.n_boundaries == 2 && up.n_boundaries_moved == 2);

        const auto down = layout({true, false, false, true}, S, 4 * S, P, false);
        CHECK(down.runs.size() == 3);
        CHECK(run_eq(down.runs[0], 0,        67 * P, true));
        CHECK(run_eq(down.runs[1], 67 * P,  202 * P, false));
        CHECK(run_eq(down.runs[2], 202 * P, 269 * P, true));
        CHECK(down.gpu_bytes_effective == 67 * P + (4 * S - 202 * P));
    }

    // a CPU run shorter than a page, 4 KiB pages
    {
        const std::vector<bool> g = {true, true, false, true, true, true};
        const auto up = layout(g, 1000, 6000, 4096, true);
        CHECK(up.runs.size() == 1 && run_eq(up.runs[0], 0, 8192, true));
        CHECK(up.gpu_bytes_requested == 5000 && up.gpu_bytes_effective == 6000);

        const auto down = layout(g, 1000, 6000, 4096, false);
        CHECK(down.runs.size() == 2 && run_eq(down.runs[0], 0, 4096, false) && run_eq(down.runs[1], 4096, 8192, true));
        CHECK(down.gpu_bytes_effective == 6000 - 4096);
    }

    // page-aligned slabs with tail padding: both rules give the same result
    {
        const std::vector<bool> g = {false, true, false};
        for (bool gpu_up : {true, false}) {
            const auto l = layout(g, 8192, 3 * 8192 + 100, 4096, gpu_up);
            CHECK(l.runs.size() == 3);
            CHECK(run_eq(l.runs[1], 8192, 16384, true));
            CHECK(run_eq(l.runs[2], 16384, 28672, false));
            CHECK(l.n_boundaries_moved == 0 && l.gpu_bytes_effective == 8192);
        }
    }

    // all experts on one side
    {
        const auto l = layout({false, false, false}, 5000, 15000, 4096, true);
        CHECK(l.runs.size() == 1 && run_eq(l.runs[0], 0, 16384, false) && l.gpu_bytes_effective == 0);
    }

    // random placements: aligned and contiguous (checked by ggml_cuda_moe_snap_runs), and
    // gpu-up keeps each GPU expert in GPU pages, gpu-down keeps each CPU expert in CPU pages
    std::mt19937 rng(42);
    for (size_t page : {(size_t) 4096, (size_t) 65536}) {
        for (int iter = 0; iter < 2000; ++iter) {
            const int n_expert = 1 + rng() % 40;
            const size_t slab  = 1 + rng() % (3 * page);
            const size_t total = n_expert * slab + rng() % 300;
            std::vector<bool> g(n_expert);
            for (int e = 0; e < n_expert; ++e) {
                g[e] = rng() % 3 == 0;
            }
            for (bool gpu_up : {true, false}) {
                ggml_cuda_moe_layout l;
                bool ok = true;
                try {
                    l = layout(g, slab, total, page, gpu_up);
                } catch (const std::exception & e) {
                    fprintf(stderr, "layout failed: %s\n", e.what());
                    ok = false;
                }
                CHECK(ok);
                if (!ok) {
                    continue;
                }
                const auto placement_at = [&](size_t off) {
                    for (const auto & r : l.runs) {
                        if (off >= r.begin && off < r.end) {
                            return (int) r.gpu;
                        }
                    }
                    return -1;
                };
                for (int e = 0; e < n_expert; ++e) {
                    if (g[e] == gpu_up) {
                        CHECK(placement_at(e * slab) == (int) g[e]);
                        CHECK(placement_at((e + 1) * slab - 1) == (int) g[e]);
                    }
                }
                const int64_t diff = (int64_t) l.gpu_bytes_effective - (int64_t) l.gpu_bytes_requested;
                CHECK(gpu_up ? diff >= 0 : diff <= 0);
                CHECK((size_t) std::llabs(diff) <= (size_t) l.n_boundaries * page);
            }
        }
    }

    CHECK(throws([] { layout({true}, 100, 50, 4096, true); }));
}

int main() {
    test_select();
    test_plan();
    test_counts_file();
    test_layout();

    if (n_failed > 0) {
        fprintf(stderr, "test-moe-offload: %d check(s) failed\n", n_failed);
        return 1;
    }
    printf("test-moe-offload: all checks passed\n");
    return 0;
}
