// MoE offload: expert selection, page ranges of placed buffers, count file parsing,
// and, on a device with placed buffers (GH200 in NUMA mode), mul_mat_id on a placed tensor against the CPU

#include "testing.h"

#include "../src/llama-moe-placement.h"
#include "../ggml/src/ggml-cuda/placed.cuh"

#include "common.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// moe_offload/testdata/synthetic_counts_small.json
static const std::vector<llama_moe_expert_count> synthetic_counts = {
    {1, 0, 5}, {1, 1, 9}, {1, 2, 9}, {1, 3, 0}, {1, 4, 1}, {1, 5, 7}, {1, 6, 2}, {1, 7, 3},
    {2, 0, 9}, {2, 2, 4}, {2, 3, 4}, {2, 5, 8}, {2, 6, 0.5},
    {3, 0, 1}, {3, 1, 1}, {3, 2, 1}, {3, 3, 1}, {3, 4, 1}, {3, 5, 1}, {3, 6, 1}, {3, 7, 1},
    {5, 7, 100}, {5, 6, 9}, {5, 1, 2},
};
static constexpr int64_t synthetic_n_expert     = 8;
static constexpr size_t  synthetic_expert_bytes = 32u*1024*1024;

using expected_t = std::map<int32_t, std::vector<int32_t>>;

static expected_t device_experts(const llama_moe_placement & p) {
    expected_t res;
    for (const auto & l : p.layers) {
        auto & v = res[l.il];
        for (int32_t e = 0; e < (int32_t) l.on_device.size(); ++e) {
            if (l.on_device[e]) {
                v.push_back(e);
            }
        }
    }
    return res;
}

static llama_moe_placement select_synthetic(size_t budget, llama_moe_offload_policy policy, std::vector<int32_t> devices = {0, 0, 0, 0}) {
    const std::vector<int32_t> ils = {1, 2, 3, 5};
    std::vector<llama_moe_placement_layer> layers;
    for (size_t i = 0; i < ils.size(); ++i) {
        layers.push_back({ ils[i], devices[i], synthetic_expert_bytes });
    }
    return llama_moe_placement_select(layers, synthetic_n_expert, synthetic_counts.data(), synthetic_counts.size(), budget, policy);
}

// expected values from .claude/skills/implement-moe-offload/scripts/plan_placement.py on the same counts, --num-experts 8
static void test_select_matches_reference(testing & t) {
    const size_t B = synthetic_expert_bytes;

    // --gpu-experts 9
    t.assert_true("global 9", device_experts(select_synthetic(9*B, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL)) ==
        expected_t{{1, {0, 1, 2, 5}}, {2, {0, 2, 5}}, {3, {}}, {5, {6, 7}}});
    // a budget between two experts rounds down
    t.assert_true("global 9.5", device_experts(select_synthetic(9*B + B/2, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL)) ==
        expected_t{{1, {0, 1, 2, 5}}, {2, {0, 2, 5}}, {3, {}}, {5, {6, 7}}});
    // --gpu-experts-per-layer 3
    t.assert_true("per-layer 3", device_experts(select_synthetic(12*B, LLAMA_MOE_OFFLOAD_POLICY_PER_LAYER)) ==
        expected_t{{1, {1, 2, 5}}, {2, {0, 2, 5}}, {3, {0, 1, 2}}, {5, {1, 6, 7}}});
    // --gpu-budget-gib 0.25 --expert-bytes 33554432
    t.assert_true("global 0.25 GiB", device_experts(select_synthetic(size_t(1) << 28, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL)) ==
        expected_t{{1, {0, 1, 2, 5}}, {2, {0, 5}}, {3, {}}, {5, {6, 7}}});
    // --gpu-experts 0 and 40
    t.assert_true("global 0", device_experts(select_synthetic(0, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL)) ==
        expected_t{{1, {}}, {2, {}}, {3, {}}, {5, {}}});
    const std::vector<int32_t> all = {0, 1, 2, 3, 4, 5, 6, 7};
    t.assert_true("global 40", device_experts(select_synthetic(40*B, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL)) ==
        expected_t{{1, all}, {2, all}, {3, all}, {5, all}});

    // weighted hit rate 0.886427 for --gpu-experts 9
    const auto p = select_synthetic(9*B, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL);
    double dev = 0.0, tot = 0.0;
    for (const auto & l : p.layers) {
        dev += l.count_device;
        tot += l.count_total;
    }
    t.assert_true("hit rate", std::fabs(dev/tot - 0.886427) < 1e-6);
}

static void test_select_devices(testing & t) {
    const size_t B = synthetic_expert_bytes;

    // layer 3 not placed (e.g. a CPU layer): it is validated but gets no experts in device memory
    auto p = select_synthetic(9*B, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL, {0, 0, -1, 0});
    t.assert_true("unplaced layer", p.find_placed(3) == nullptr && p.find_placed(5) != nullptr);
    t.assert_true("unplaced layer selection", device_experts(p) == expected_t{{1, {0, 1, 2, 5}}, {2, {0, 2, 5}}, {3, {}}, {5, {6, 7}}});

    // two devices with two layers each share the budget equally, each selects among its own layers
    p = select_synthetic(10*B, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL, {0, 0, 1, 1});
    t.assert_equal("budget dev 0", 5*B, p.budgets.at(0));
    t.assert_equal("budget dev 1", 5*B, p.budgets.at(1));
    t.assert_true("two devices", device_experts(p) == expected_t{{1, {1, 2, 5}}, {2, {0, 5}}, {3, {0, 1}}, {5, {1, 6, 7}}});
}

static void test_select_errors(testing & t) {
    std::vector<llama_moe_placement_layer> layers = { {1, 0, 1024}, {2, 0, 1024} };
    auto fails = [&](std::vector<llama_moe_expert_count> counts, const std::string & needle) {
        try {
            llama_moe_placement_select(layers, 4, counts.data(), counts.size(), 4096, LLAMA_MOE_OFFLOAD_POLICY_GLOBAL);
        } catch (const std::runtime_error & e) {
            return std::string(e.what()).find(needle) != std::string::npos;
        }
        return false;
    };
    t.assert_true("unknown layer",   fails({{1, 0, 1}, {2, 0, 1}, {0, 0, 1}}, "layer 0"));
    t.assert_true("expert >= n",     fails({{1, 4, 1}, {2, 0, 1}}, "expert 4"));
    t.assert_true("negative count",  fails({{1, 0, -1}, {2, 0, 1}}, ">= 0"));
    t.assert_true("nan count",       fails({{1, 0, NAN}, {2, 0, 1}}, ">= 0"));
    t.assert_true("duplicate",       fails({{1, 0, 1}, {1, 0, 2}, {2, 0, 1}}, "twice"));
    t.assert_true("missing layer",   fails({{1, 0, 1}}, "MoE layer 2"));
    t.assert_true("ok", !fails({{1, 0, 1}, {2, 3, 0}}, ""));
}

// checks the invariants of ggml_cuda_placed_ranges and returns the device bytes
static size_t check_ranges(testing & t, const std::string & name, const std::vector<bool> & on, size_t slab, size_t page, ggml_cuda_placed_rounding rounding) {
    const int64_t n = on.size();
    const size_t size = (n*slab + page - 1) / page * page;
    std::unique_ptr<bool[]> arr(new bool[n]);
    std::copy(on.begin(), on.end(), arr.get());
    const auto r = ggml_cuda_placed_ranges(arr.get(), n, slab, size, page, rounding);

    bool ok = !r.empty() && r.front().begin == 0 && r.back().end == size;
    size_t device = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        ok = ok && r[i].begin % page == 0 && r[i].end % page == 0 && r[i].end > r[i].begin;
        ok = ok && (i == 0 || (r[i].begin == r[i - 1].end && r[i].on_device != r[i - 1].on_device));
        device += r[i].on_device ? r[i].end - r[i].begin : 0;
    }
    t.assert_true(name + ": sorted, aligned, alternating, full cover", ok);

    // every byte of an expert is on its side, except the boundary pages given to the other side by the rounding rule
    auto side = [&](size_t off) {
        for (const auto & x : r) {
            if (off >= x.begin && off < x.end) {
                return x.on_device;
            }
        }
        return !on[off/slab];
    };
    size_t wrong = 0;
    for (int64_t e = 0; e < n; ++e) {
        for (size_t off = e*slab; off < (e + 1)*slab; off += std::max<size_t>(1, slab/64)) {
            if (side(off) != on[e]) {
                const bool allowed = rounding == GGML_CUDA_PLACED_ROUNDING_DEVICE_UP ? !on[e] : on[e];
                wrong += allowed ? 0 : 1;
            }
        }
    }
    t.assert_equal(name + ": no byte on the wrong side for the rule", (size_t) 0, wrong);
    return device;
}

static void test_ranges(testing & t) {
    for (size_t page : {(size_t) 4096, (size_t) 65536}) {
        const std::string p = std::to_string(page/1024) + "K";
        for (auto rounding : {GGML_CUDA_PLACED_ROUNDING_DEVICE_UP, GGML_CUDA_PLACED_ROUNDING_DEVICE_DOWN}) {
            const bool up = rounding == GGML_CUDA_PLACED_ROUNDING_DEVICE_UP;
            const std::string name = p + (up ? " up" : " down");
            const std::vector<bool> on = {true, false, false, true, true, false, true, false};

            // slab a multiple of the page: both rules give the exact request
            size_t dev = check_ranges(t, name + " aligned", on, 4*page, page, rounding);
            t.assert_equal(name + " aligned device bytes", 4*4*page, dev);

            // slab not a multiple of the page: UP never gives less, DOWN never gives more, at most one page per boundary
            const size_t slab = 3*page + 1000;
            dev = check_ranges(t, name + " unaligned", on, slab, page, rounding);
            const size_t requested = 4*slab;
            const size_t n_boundaries = 6;
            t.assert_true(name + " unaligned device bytes", up ? dev >= requested && dev - requested <= n_boundaries*page + page
                                                               : dev <= requested && requested - dev <= n_boundaries*page);

            // a run shorter than a page vanishes, its bytes go to the neighbours
            check_ranges(t, name + " short run", {false, true, false, false}, page/4, page, rounding);
            check_ranges(t, name + " all device", {true, true, true}, page/3, page, rounding);
            check_ranges(t, name + " all host", {false, false}, 5*page + 7, page, rounding);
        }
    }

    bool arr[2] = {true, false};
    t.assert_true("size not a page multiple", ggml_cuda_placed_ranges(arr, 2, 100, 300, 256, GGML_CUDA_PLACED_ROUNDING).empty());
}

static void test_counts_file(testing & t) {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "test-moe-placement-counts.json";
    auto load = [&](const std::string & text) {
        std::ofstream(path) << text;
        return common_moe_offload_counts_load(path.string());
    };
    auto fails = [&](const std::string & text) {
        try {
            load(text);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    const auto c = load("{\"3\": {\"0\": 2, \"7\": 1.5}, \"10\": {\"1\": 0}}");
    t.assert_equal("n", (size_t) 3, c.size());
    bool found = false;
    for (const auto & x : c) {
        found = found || (x.il == 3 && x.expert == 7 && x.count == 1.5);
    }
    t.assert_true("entry", found);

    t.assert_true("not json",      fails("{"));
    t.assert_true("array",         fails("[1, 2]"));
    t.assert_true("empty",         fails("{}"));
    t.assert_true("bad layer",     fails("{\"blk.3\": {\"0\": 1}}"));
    t.assert_true("signed layer",  fails("{\"-1\": {\"0\": 1}}"));
    t.assert_true("bad expert",    fails("{\"3\": {\"e0\": 1}}"));
    t.assert_true("empty layer",   fails("{\"3\": {}}"));
    t.assert_true("negative",      fails("{\"3\": {\"0\": -2}}"));
    t.assert_true("string count",  fails("{\"3\": {\"0\": \"2\"}}"));
    t.assert_true("missing file",  [&] { try { common_moe_offload_counts_load("/nonexistent/counts.json"); } catch (const std::invalid_argument &) { return true; } return false; }());

    std::filesystem::remove(path);
}

// on a device with placed buffers: mul_mat_id with the expert weights in a placed buffer must match the CPU
static bool placement_alternate(const ggml_tensor * tensor, bool * expert_on_device, void * user_data) {
    for (int64_t e = 0; e < tensor->ne[2]; ++e) {
        expert_on_device[e] = (e % 3) == 0 || e == tensor->ne[2] - 1;
    }
    return true;
    GGML_UNUSED(user_data);
}

static void test_placed_mul_mat_id(testing & t) {
    ggml_backend_dev_t gpu = nullptr;
    ggml_backend_dev_placed_buffer_type_new_t new_fn = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !new_fn; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        new_fn = (ggml_backend_dev_placed_buffer_type_new_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_placed_buffer_type_new");
        gpu = dev;
    }
    if (!new_fn) {
        t.skip("no GPU with placed buffers in this build");
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu);
    auto free_fn   = (ggml_backend_placed_buffer_type_free_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_buffer_type_free");
    auto verify_fn = (ggml_backend_placed_buffer_verify_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_buffer_verify");
    auto live_fn   = (ggml_backend_placed_live_bytes_t)       ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_live_bytes");
    t.assert_true("procs", free_fn && verify_fn && live_fn);

    ggml_backend_buffer_type_t buft = new_fn(gpu, placement_alternate, nullptr);
    if (!buft) {
        t.skip("the GPU cannot read host memory in place (see the log)");
        return;
    }

    ggml_backend_t backend_gpu = ggml_backend_dev_init(gpu, nullptr);
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    const size_t live_before = live_fn();

    // ne0 not a multiple of 512 and slabs not a multiple of the page, to test row padding and unaligned boundaries
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0}) {
        for (int n_tokens : {1, 7, 64}) {
            const int64_t k = 2304, m = 200, n_expert = 13, n_used = 4;
            const std::string name = std::string(ggml_type_name(type)) + " n_tokens=" + std::to_string(n_tokens);

            ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_tensor * w_gpu = ggml_new_tensor_3d(ctx_w, type, k, m, n_expert);
            ggml_set_name(w_gpu, "blk.0.ffn_up_exps.weight");
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
            t.assert_true(name + ": alloc", buf_w != nullptr);
            if (!buf_w) {
                ggml_free(ctx_w);
                continue;
            }
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            std::mt19937 rng(42);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> wf(k*m*n_expert);
            for (auto & v : wf) {
                v = dist(rng);
            }
            std::vector<uint8_t> wq(ggml_nbytes(w_gpu));
            if (type == GGML_TYPE_F32) {
                memcpy(wq.data(), wf.data(), wq.size());
            } else {
                ggml_quantize_chunk(type, wf.data(), wq.data(), 0, m*n_expert, k, nullptr);
            }
            ggml_backend_tensor_set(w_gpu, wq.data(), 0, wq.size());

            std::vector<uint8_t> back(wq.size());
            ggml_backend_tensor_get(w_gpu, back.data(), 0, back.size());
            t.assert_true(name + ": readback", back == wq);
            t.assert_equal(name + ": misplaced pages", (size_t) 0, verify_fn(buf_w));

            std::vector<float> x(k*n_tokens);
            for (auto & v : x) {
                v = dist(rng);
            }
            std::vector<int32_t> ids(n_used*n_tokens);
            for (int i = 0; i < n_tokens; ++i) {
                for (int j = 0; j < n_used; ++j) {
                    ids[i*n_used + j] = (i*5 + j*3) % n_expert;
                }
            }

            auto run = [&](ggml_backend_t backend, ggml_tensor * w) {
                ggml_init_params gp = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                ggml_context * ctx = ggml_init(gp);
                ggml_tensor * tx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n_tokens);
                ggml_tensor * tids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
                ggml_tensor * out  = ggml_mul_mat_id(ctx, w, tx, tids);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(tx,   x.data(),   0, ggml_nbytes(tx));
                ggml_backend_tensor_set(tids, ids.data(), 0, ggml_nbytes(tids));
                ggml_backend_graph_compute(backend, gf);
                std::vector<float> res(ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };

            // reference: the same weights in a CPU buffer
            ggml_context * ctx_c = ggml_init(ip);
            ggml_tensor * w_cpu = ggml_new_tensor_3d(ctx_c, type, k, m, n_expert);
            ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, backend_cpu);
            ggml_backend_tensor_set(w_cpu, wq.data(), 0, wq.size());

            const auto r_gpu = run(backend_gpu, w_gpu);
            const auto r_cpu = run(backend_cpu, w_cpu);
            double err = 0.0, ref = 0.0;
            for (size_t i = 0; i < r_cpu.size(); ++i) {
                err += (r_gpu[i] - r_cpu[i])*(r_gpu[i] - r_cpu[i]);
                ref += r_cpu[i]*r_cpu[i];
            }
            const double nmse = err / std::max(ref, 1e-30);
            t.log(name + ": nmse " + std::to_string(nmse));
            t.assert_true(name + ": GPU on placed buffer matches CPU", nmse < (type == GGML_TYPE_F32 ? 1e-6 : 5e-4));

            ggml_backend_buffer_free(buf_c);
            ggml_free(ctx_c);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx_w);
        }
    }

    t.assert_equal("no placed bytes left after free", live_before, live_fn());

    ggml_backend_free(backend_cpu);
    ggml_backend_free(backend_gpu);
    free_fn(buft);
}

int main() {
    testing t;
    t.test("select_matches_reference", test_select_matches_reference);
    t.test("select_devices",           test_select_devices);
    t.test("select_errors",            test_select_errors);
    t.test("placed_ranges",            test_ranges);
    t.test("counts_file",              test_counts_file);
    ggml_backend_load_all();
    t.test("placed_mul_mat_id",        test_placed_mul_mat_id);
    return t.summary();
}
