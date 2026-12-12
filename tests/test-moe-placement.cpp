// MoE offload: expert selection, page ranges, the NUMA mapping, count file parsing,
// and, on a GPU that reads host memory in place (GH200 in NUMA mode), mul_mat_id on a placed mapping wrapped as a plain GPU buffer against the CPU

#include "testing.h"

#include "../src/llama-moe-placement.h"

#include "common.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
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

// the runs of a tensor with n experts of slab bytes, padded to the page; the padding goes with the last expert
static std::vector<llama_moe_range> expert_runs(const std::vector<bool> & on, size_t slab, size_t page) {
    std::vector<llama_moe_range> runs;
    for (size_t e = 0; e < on.size(); ++e) {
        const size_t end = e + 1 == on.size() ? GGML_PAD(on.size()*slab, page) : (e + 1)*slab;
        if (!runs.empty() && runs.back().on_device == on[e]) {
            runs.back().end = end;
        } else {
            runs.push_back({ e*slab, end, (bool) on[e] });
        }
    }
    return runs;
}

// checks the invariants of llama_moe_page_ranges and returns the device bytes
static size_t check_ranges(testing & t, const std::string & name, const std::vector<bool> & on, size_t slab, size_t page, bool device_up) {
    const auto runs = expert_runs(on, slab, page);
    const size_t size = runs.back().end;
    const auto r = llama_moe_page_ranges(runs, page, device_up);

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
    for (size_t e = 0; e < on.size(); ++e) {
        for (size_t off = e*slab; off < (e + 1)*slab; off += std::max<size_t>(1, slab/64)) {
            if (side(off) != on[e]) {
                wrong += (device_up ? !on[e] : on[e]) ? 0 : 1;
            }
        }
    }
    t.assert_equal(name + ": no byte on the wrong side for the rule", (size_t) 0, wrong);
    return device;
}

static void test_ranges(testing & t) {
    for (size_t page : {(size_t) 4096, (size_t) 65536}) {
        const std::string p = std::to_string(page/1024) + "K";
        for (bool up : {true, false}) {
            const std::string name = p + (up ? " up" : " down");
            const std::vector<bool> on = {true, false, false, true, true, false, true, false};

            // slab a multiple of the page: both rules give the exact request
            size_t dev = check_ranges(t, name + " aligned", on, 4*page, page, up);
            t.assert_equal(name + " aligned device bytes", 4*4*page, dev);

            // slab not a multiple of the page: UP never gives less, DOWN never gives more, at most one page per boundary
            const size_t slab = 3*page + 1000;
            dev = check_ranges(t, name + " unaligned", on, slab, page, up);
            const size_t requested = 4*slab;
            const size_t n_boundaries = 6;
            t.assert_true(name + " unaligned device bytes", up ? dev >= requested && dev - requested <= n_boundaries*page
                                                               : dev <= requested && requested - dev <= n_boundaries*page);

            // a run shorter than a page vanishes, its bytes go to the neighbours
            check_ranges(t, name + " short run", {false, true, false, false}, page/4, page, up);
            check_ranges(t, name + " all device", {true, true, true}, page/3, page, up);
            check_ranges(t, name + " all host", {false, false}, 5*page + 7, page, up);
        }
    }
}

// mmap, mbind, populate, verify and unmap; without a GPU NUMA node both sides use node 0
static void test_mapping(testing & t) {
#ifdef __linux__
    const size_t page = llama_moe_mapping::page_size();
    const size_t live_before = llama_moe_mapping::live_bytes();
    {
        const auto ranges = llama_moe_page_ranges(expert_runs({true, false, true}, 3*page + 100, page), page, LLAMA_MOE_DEVICE_UP);
        llama_moe_mapping m(ranges, 0, 0);
        t.assert_equal("size", GGML_PAD(9*page + 300, page), m.size());
        t.assert_equal("bytes", m.size(), m.bytes(true) + m.bytes(false));
        memset(m.addr(), 1, m.size());
        t.assert_equal("pages on node 0", (size_t) 0, m.verify("test"));
        t.assert_equal("live bytes", live_before + m.size(), llama_moe_mapping::live_bytes());
    }
    t.assert_equal("live bytes after unmap", live_before, llama_moe_mapping::live_bytes());

    bool threw = false;
    try {
        llama_moe_mapping m({ { 0, page, true } }, 1 << 20, 0);
    } catch (const std::runtime_error & e) {
        threw = std::string(e.what()).find("mbind") != std::string::npos;
    }
    t.assert_true("invalid node fails in mbind", threw);
    t.assert_equal("live bytes after failure", live_before, llama_moe_mapping::live_bytes());
#else
    t.skip("Linux only");
#endif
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

// on a GPU that reads host memory in place: mul_mat_id with the expert weights in a placed mapping must match the CPU
static void test_placed_mul_mat_id(testing & t) {
    ggml_backend_dev_t gpu = nullptr;
    ggml_backend_dev_get_numa_nodes_t get_nodes = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !get_nodes; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            get_nodes = (ggml_backend_dev_get_numa_nodes_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_numa_nodes");
            gpu = dev;
        }
    }
    int device_node = -1;
    int host_node   = -1;
    if (!get_nodes || !get_nodes(gpu, &device_node, &host_node)) {
        t.skip("no GPU that reads host memory in place (see the log)");
        return;
    }
    t.log("device node " + std::to_string(device_node) + ", host node " + std::to_string(host_node));

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(gpu);
    ggml_backend_t backend_gpu = ggml_backend_dev_init(gpu, nullptr);
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    const size_t live_before = llama_moe_mapping::live_bytes();
    const size_t page = llama_moe_mapping::page_size();

    // ne0 not a multiple of 512 and slabs not a multiple of the page, to test row padding and unaligned boundaries
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4}) {
        for (int n_tokens : {1, 7, 64}) {
            const int64_t k = 2304, m = 200, n_expert = 13, n_used = 4;
            const std::string name = std::string(ggml_type_name(type)) + " n_tokens=" + std::to_string(n_tokens);

            ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx_w = ggml_init(ip);
            ggml_tensor * w_gpu = ggml_new_tensor_3d(ctx_w, type, k, m, n_expert);

            // experts 0, 3, 6, 9, 12 in device memory, the rest in host memory, laid out as llama_model does
            std::vector<bool> on(n_expert);
            for (int64_t e = 0; e < n_expert; ++e) {
                on[e] = e % 3 == 0;
            }
            std::vector<llama_moe_range> runs = expert_runs(on, w_gpu->nb[2], page);
            runs.back().end = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, w_gpu), page);
            auto mapping = std::make_unique<llama_moe_mapping>(llama_moe_page_ranges(runs, page, LLAMA_MOE_DEVICE_UP), device_node, host_node);
            ggml_backend_buffer_t buf_w = ggml_backend_dev_buffer_from_host_ptr(gpu, mapping->addr(), mapping->size(), mapping->size());
            t.assert_true(name + ": wrapped as a plain GPU buffer", buf_w != nullptr && ggml_backend_buffer_get_type(buf_w) == buft);
            if (!buf_w) {
                ggml_free(ctx_w);
                continue;
            }
            ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            t.assert_true(name + ": tensor alloc", ggml_backend_tensor_alloc(buf_w, w_gpu, mapping->addr()) == GGML_STATUS_SUCCESS);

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
            t.assert_equal(name + ": misplaced pages after load", (size_t) 0, mapping->verify("after load"));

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

            // before_sync runs while the graph may still be in flight
            auto run = [&](ggml_backend_t backend, ggml_tensor * w, const std::function<void()> & before_sync = {}) {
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
                ggml_backend_graph_compute_async(backend, gf);
                if (before_sync) {
                    before_sync();
                }
                ggml_backend_synchronize(backend);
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
            t.assert_true(name + ": GPU on placed mapping matches CPU", nmse < (type == GGML_TYPE_F32 ? 1e-6 : 5e-4));
            t.assert_equal(name + ": misplaced pages after compute", (size_t) 0, mapping->verify("after compute"));

            // free while the GPU may still read the mapping: the buffer waits for the device, then the mapping is unmapped
            run(backend_gpu, w_gpu, [&] {
                ggml_backend_buffer_free(buf_w);
                mapping.reset();
            });

            ggml_backend_buffer_free(buf_c);
            ggml_free(ctx_c);
            ggml_free(ctx_w);
        }
    }

    t.assert_equal("no mapped bytes left after free", live_before, llama_moe_mapping::live_bytes());

    ggml_backend_free(backend_cpu);
    ggml_backend_free(backend_gpu);
}

int main() {
    testing t;
    t.test("select_matches_reference", test_select_matches_reference);
    t.test("select_devices",           test_select_devices);
    t.test("select_errors",            test_select_errors);
    t.test("page_ranges",              test_ranges);
    t.test("mapping",                  test_mapping);
    t.test("counts_file",              test_counts_file);
    ggml_backend_load_all();
    t.test("placed_mul_mat_id",        test_placed_mul_mat_id);
    return t.summary();
}
