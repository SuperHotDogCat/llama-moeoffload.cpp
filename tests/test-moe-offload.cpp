#include "testing.h"

#include "../src/llama-moe-offload.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct selection_case {
    const char * name;
    int64_t n_expert;
    std::vector<llama_moe_offload_count> counts;
    std::vector<int32_t> layers;
    size_t expert_size;
    llama_moe_offload_budget budget_type;
    int64_t budget;
    llama_moe_offload_policy policy;
    std::map<int32_t, std::vector<int32_t>> expected; // device experts per layer
};

static const std::vector<selection_case> selection_cases = {
#include "test-moe-offload-cases.inc"
};

static void test_selection(testing & t, const selection_case & c) {
    const auto counts = llama_moe_offload_parse_counts(c.counts.data(), c.counts.size(), c.layers, c.n_expert);

    std::vector<llama_moe_offload_layer> layers;
    for (int32_t il : c.layers) {
        layers.push_back({ il, 0, c.expert_size });
    }
    llama_moe_offload_params params = {};
    params.budget_type = c.budget_type;
    params.budget      = c.budget;
    params.policy      = c.policy;

    const auto placement = llama_moe_offload_select(counts, layers, params);
    t.assert_equal("number of layers", c.expected.size(), placement.size());
    for (const auto & [il, gpu] : c.expected) {
        std::vector<int32_t> got;
        const auto & mask = placement.at(il);
        for (int32_t e = 0; e < (int32_t) mask.size(); e++) {
            if (mask[e]) {
                got.push_back(e);
            }
        }
        t.assert_true("layer " + std::to_string(il) + " matches plan_placement.py", got == gpu);
    }
}

// two devices select independently: same result as each device alone
static void test_per_device(testing & t) {
    const selection_case & c = selection_cases.front();
    const auto counts = llama_moe_offload_parse_counts(c.counts.data(), c.counts.size(), c.layers, c.n_expert);
    llama_moe_offload_params params = {};
    params.budget_type = LLAMA_MOE_OFFLOAD_BUDGET_EXPERTS;
    params.budget      = 5;

    std::vector<llama_moe_offload_layer> both, dev0, dev1;
    for (size_t i = 0; i < c.layers.size(); i++) {
        const llama_moe_offload_layer l = { c.layers[i], (int32_t) (i % 2), 1000 };
        both.push_back(l);
        (l.dev == 0 ? dev0 : dev1).push_back(l);
    }
    auto p_both = llama_moe_offload_select(counts, both, params);
    auto p0 = llama_moe_offload_select(counts, dev0, params);
    auto p1 = llama_moe_offload_select(counts, dev1, params);
    p0.insert(p1.begin(), p1.end());
    t.assert_true("per-device budget", p_both == p0);
}

static void expect_throw(testing & t, const std::string & name, const std::vector<llama_moe_offload_count> & counts) {
    bool thrown = false;
    try {
        llama_moe_offload_parse_counts(counts.data(), counts.size(), { 1, 2 }, 4);
    } catch (const std::runtime_error &) {
        thrown = true;
    }
    t.assert_true(name, thrown);
}

static void test_parse_errors(testing & t) {
    expect_throw(t, "not a MoE layer", { { 0, 0, 1.0 } });
    expect_throw(t, "expert >= n_expert", { { 1, 4, 1.0 } });
    expect_throw(t, "negative expert", { { 1, -1, 1.0 } });
    expect_throw(t, "negative count", { { 1, 0, -1.0 } });
    expect_throw(t, "nan count", { { 1, 0, std::nan("") } });
    expect_throw(t, "inf count", { { 1, 0, std::numeric_limits<double>::infinity() } });
    expect_throw(t, "duplicate", { { 1, 0, 1.0 }, { 1, 0, 2.0 } });
    expect_throw(t, "empty", {});

    const auto c = llama_moe_offload_parse_counts(std::vector<llama_moe_offload_count>{ { 2, 3, 7.0 } }.data(), 1, { 1, 2 }, 4);
    t.assert_true("missing layer is all zero", c.at(1) == std::vector<double>(4, 0.0));
    t.assert_true("missing expert is zero", c.at(2) == (std::vector<double>{ 0.0, 0.0, 0.0, 7.0 }));

    llama_moe_offload_params params = {};
    bool thrown = false;
    try {
        llama_moe_offload_select(c, { { 1, 0, 1 } }, params);
    } catch (const std::runtime_error &) {
        thrown = true;
    }
    t.assert_true("no budget", thrown);
}

// reference: a granule is in device memory if any (GPU_UP) or all (GPU_DOWN) of its bytes belong to device experts
// bytes past the experts (padding) belong to the last expert
static bool reference_granule(const std::vector<bool> & on_device, size_t slab, size_t g0, size_t g1, llama_moe_offload_rounding rounding) {
    const size_t n = on_device.size();
    bool any = false, all = true;
    const size_t e_first = std::min(g0 / slab, n - 1);
    const size_t e_last  = std::min((g1 - 1) / slab, n - 1);
    for (size_t e = e_first; e <= e_last; e++) {
        any = any || on_device[e];
        all = all && on_device[e];
    }
    return rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP ? any : all;
}

static void test_ranges(testing & t) {
    size_t n_checked = 0, n_bad = 0;
    for (size_t gran : { (size_t) 4096, (size_t) 65536 }) {
        const std::vector<size_t> slabs = { 7, gran / 3, gran - 1, gran, gran + 1, 3 * gran / 2, 2 * gran, 5 * gran + 128 };
        for (size_t slab : slabs) {
            for (size_t pad : { (size_t) 0, (size_t) 100 }) {
                for (auto rounding : { LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN }) {
                    const size_t n_expert = 7;
                    for (uint32_t m = 0; m < (1u << n_expert); m++) {
                        std::vector<bool> on_device(n_expert);
                        for (size_t e = 0; e < n_expert; e++) {
                            on_device[e] = (m >> e) & 1;
                        }
                        const size_t alloc = n_expert * slab + pad;
                        const auto ranges = llama_moe_offload_ranges(on_device, slab, alloc, gran, rounding);
                        const size_t total = (alloc + gran - 1) / gran * gran;
                        bool ok = true;
                        size_t expect = 0;
                        for (size_t i = 0; i < ranges.size(); i++) {
                            const auto & r = ranges[i];
                            ok = ok && r.offset == expect && r.size > 0 && r.offset % gran == 0 && r.size % gran == 0;
                            ok = ok && (i == 0 || ranges[i - 1].on_device != r.on_device); // merged
                            for (size_t g = r.offset; g < r.offset + r.size && ok; g += gran) {
                                ok = r.on_device == reference_granule(on_device, slab, g, g + gran, rounding);
                            }
                            expect += r.size;
                        }
                        ok = ok && expect == total;

                        // device bytes bound the request: >= with GPU_UP, <= with GPU_DOWN
                        size_t requested = 0;
                        for (bool d : on_device) {
                            requested += d ? slab : 0;
                        }
                        const size_t effective = llama_moe_offload_device_bytes(ranges, n_expert * slab);
                        ok = ok && (rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP ? effective >= requested : effective <= requested);
                        if (slab % gran == 0) {
                            ok = ok && effective == requested; // aligned slabs place each expert exactly
                        }

                        n_checked++;
                        if (!ok) {
                            n_bad++;
                            if (n_bad <= 5) {
                                t.log("mismatch: gran " + std::to_string(gran) + " slab " + std::to_string(slab) + " pad " + std::to_string(pad) +
                                      " rounding " + std::to_string(rounding) + " mask " + std::to_string(m));
                            }
                        }
                    }
                }
            }
        }
    }
    t.assert_equal("ranges checked", (size_t) 2 * 8 * 2 * 2 * 128, n_checked);
    t.assert_equal("ranges that differ from the reference", (size_t) 0, n_bad);
}

int main(int argc, char ** argv) {
    testing t;
    t.verbose = argc > 1 && std::string(argv[1]) == "-v";
    for (const auto & c : selection_cases) {
        t.test(std::string("select.") + c.name, [&](testing & t) { test_selection(t, c); });
    }
    t.test("select.per_device", test_per_device);
    t.test("parse_errors", test_parse_errors);
    t.test("ranges", test_ranges);
    return t.summary();
}
