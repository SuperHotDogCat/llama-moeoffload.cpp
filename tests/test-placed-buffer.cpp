// placed buffer types (MoE offload): a GPU reads expert tensors in place from mixed device / host memory
// skips when no device has a placed buffer type (e.g. not a GH200 or the driver mode does not allow it)

#include "testing.h"

#include "../src/llama-moe-offload.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

struct placed_api {
    ggml_backend_placed_buffer_type_new_t        fn_new  = nullptr;
    ggml_backend_placed_buffer_type_free_t       fn_free = nullptr;
    ggml_backend_placed_buffer_type_set_ranges_t fn_set  = nullptr;
};

static placed_api get_api(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    placed_api api;
    api.fn_new  = (ggml_backend_placed_buffer_type_new_t)        ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_buffer_type_new");
    api.fn_free = (ggml_backend_placed_buffer_type_free_t)       ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_buffer_type_free");
    api.fn_set  = (ggml_backend_placed_buffer_type_set_ranges_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_buffer_type_set_ranges");
    return api;
}

static long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            return atol(line.c_str() + 6);
        }
    }
    return -1;
}

// k x n x E weights, expert slab k*n*4 bytes is not a multiple of a page or of 2 MiB
static const int64_t K = 1000, N = 33, E = 8, N_USED = 2, N_TOKENS = 4;
static const std::vector<bool> MASK = { true, false, false, true, true, false, true, false };

static float w_value(int64_t i) { return std::sin(0.001f * (float) i); }
static float x_value(int64_t i) { return std::cos(0.003f * (float) i); }
static int32_t id_value(int64_t i) { return (int32_t) ((i * 5 + 1) % E); }

// out = mul_mat_id(w, x, ids) on backend, with w already allocated
static std::vector<float> run_mul_mat_id(ggml_backend_t backend, ggml_tensor * w_src) {
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N_USED, N_TOKENS);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, N_TOKENS);
    ggml_set_input(x);
    ggml_set_input(ids);
    ggml_tensor * out = ggml_mul_mat_id(ctx, w_src, x, ids);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

    std::vector<float> xv(ggml_nelements(x));
    for (size_t i = 0; i < xv.size(); i++) {
        xv[i] = x_value(i);
    }
    std::vector<int32_t> idv(ggml_nelements(ids));
    for (size_t i = 0; i < idv.size(); i++) {
        idv[i] = id_value(i);
    }
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return res;
}

// a context with one K x N x E weight tensor allocated in buft
struct weight {
    ggml_context * ctx = nullptr;
    ggml_tensor * w = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    explicit weight(ggml_backend_buffer_type_t buft, const placed_api * api = nullptr, std::vector<ggml_backend_placed_range> * ranges_out = nullptr) {
        ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
        ctx = ggml_init(ip);
        w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, N, E);
        ggml_set_name(w, "blk.0.ffn_up_exps.weight");
        if (api) {
            const auto ranges = llama_moe_offload_ranges(MASK, w->nb[2], ggml_backend_buft_get_alloc_size(buft, w),
                ggml_backend_buft_get_alignment(buft), LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
            api->fn_set(buft, w, ranges.data(), ranges.size());
            if (ranges_out) {
                *ranges_out = ranges;
            }
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        GGML_ASSERT(buf != nullptr);
        std::vector<float> v(ggml_nelements(w));
        for (size_t i = 0; i < v.size(); i++) {
            v[i] = w_value(i);
        }
        ggml_backend_tensor_set(w, v.data(), 0, ggml_nbytes(w));
    }
    ~weight() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
};

static void test_device(testing & t, ggml_backend_dev_t dev, ggml_backend_placed_kind kind) {
    const placed_api api = get_api(dev);
    if (!api.fn_new || !api.fn_free || !api.fn_set) {
        t.skip("no placed buffer type");
        return;
    }
    ggml_backend_buffer_type_t buft = api.fn_new(dev, kind);
    if (!buft) {
        t.skip("kind not available on this system (see log)");
        return;
    }
    const std::string name = ggml_backend_buft_name(buft);
    t.log("buffer type " + name + ", granularity " + std::to_string(ggml_backend_buft_get_alignment(buft)));
    t.assert_true("device accepts the placed buffer type", ggml_backend_dev_supports_buft(dev, buft));

    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();

    {
        size_t free_before = 0, free_during = 0, total = 0;
        ggml_backend_dev_memory(dev, &free_before, &total);
        std::vector<ggml_backend_placed_range> ranges;
        weight wp(buft, &api, &ranges);
        weight wc(ggml_backend_cpu_buffer_type());
        ggml_backend_dev_memory(dev, &free_during, &total);
        printf("  device free memory reported before / with the placed buffer: %.2f / %.2f MiB (device part %.2f MiB)\n",
            free_before / 1048576.0, free_during / 1048576.0, llama_moe_offload_device_bytes(ranges, SIZE_MAX) / 1048576.0);

        // CPU write, CPU read back
        std::vector<float> back(ggml_nelements(wp.w));
        ggml_backend_tensor_get(wp.w, back.data(), 0, ggml_nbytes(wp.w));
        bool same = true;
        for (size_t i = 0; i < back.size(); i++) {
            same = same && back[i] == w_value(i);
        }
        t.assert_true("read back what was written", same);

        // GPU reads the placed experts in place
        const auto ref = run_mul_mat_id(cpu, wc.w);
        const auto got = run_mul_mat_id(gpu, wp.w);
        double max_err = 0.0;
        for (size_t i = 0; i < ref.size(); i++) {
            max_err = std::max(max_err, (double) std::fabs(ref[i] - got[i]) / (1.0 + std::fabs(ref[i])));
        }
        t.log("mul_mat_id max rel error " + std::to_string(max_err));
        t.assert_true("mul_mat_id on the GPU matches the CPU", max_err < 1e-3);

#if defined(__linux__)
        if (name.find("_numa") != std::string::npos) {
            // every page of a device range on one node, every page of a host range on another
            const size_t page = (size_t) sysconf(_SC_PAGESIZE);
            std::set<int> dev_nodes, host_nodes;
            for (const auto & r : ranges) {
                std::vector<void *> pages;
                for (size_t off = r.offset; off < r.offset + r.size; off += page) {
                    pages.push_back((char *) wp.w->data + off);
                }
                std::vector<int> status(pages.size(), -1);
                syscall(SYS_move_pages, 0, pages.size(), pages.data(), nullptr, status.data(), 0);
                for (int s : status) {
                    (r.on_device ? dev_nodes : host_nodes).insert(s);
                }
            }
            std::string msg = "device range nodes:";
            for (int n : dev_nodes) msg += " " + std::to_string(n);
            msg += ", host range nodes:";
            for (int n : host_nodes) msg += " " + std::to_string(n);
            printf("  %s\n", msg.c_str());
            t.assert_true("device ranges on one node", dev_nodes.size() == 1 && *dev_nodes.begin() >= 0);
            t.assert_true("host ranges on one other node", host_nodes.size() == 1 && *host_nodes.begin() >= 0 && host_nodes != dev_nodes);
        }
#endif
    }

    // repeated alloc/free does not leak device or host memory
    size_t free0 = 0, total = 0;
    ggml_backend_dev_memory(dev, &free0, &total);
    const long rss0 = rss_kb();
    for (int i = 0; i < 20; i++) {
        weight wp(buft, &api);
    }
    size_t free1 = 0;
    ggml_backend_dev_memory(dev, &free1, &total);
    const long rss1 = rss_kb();
    printf("  device free %.1f -> %.1f MiB, RSS %ld -> %ld kB\n", free0 / 1048576.0, free1 / 1048576.0, rss0, rss1);
    t.assert_true("device memory returns", free1 + 64ull * 1024 * 1024 >= free0);
    t.assert_true("host memory returns", rss1 <= rss0 + 64 * 1024);

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    api.fn_free(buft);
}

#if defined(__linux__)
static size_t read_size(const char * path) {
    std::ifstream f(path);
    size_t v = 0;
    f >> v;
    return v;
}

static std::string read_line(const char * path) {
    std::ifstream f(path);
    std::string s;
    std::getline(f, s);
    return s;
}

// regression: the padding fill of tensor A (init_tensor) faulted a transparent huge page that covered the start of
// tensor B before B's ranges were bound; B's device range then stayed on the host node (GH200, 512 MiB THP)
static void test_thp(testing & t, ggml_backend_dev_t dev) {
    const placed_api api = get_api(dev);
    ggml_backend_buffer_type_t buft = api.fn_new ? api.fn_new(dev, GGML_BACKEND_PLACED_NUMA) : nullptr;
    if (!buft) {
        t.skip("no numa placed buffer type");
        return;
    }
    const size_t pmd  = std::max<size_t>(read_size("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size"), 2u << 20);
    const size_t gran = ggml_backend_buft_get_alignment(buft);
    t.log("THP " + read_line("/sys/kernel/mm/transparent_hugepage/enabled") + ", PMD size " + std::to_string(pmd));

    // Q8_0 rows of 1056 elements: not a multiple of 512, so init_tensor fills padding after the data
    const int64_t ne0 = 1056;
    const int64_t ne1 = (int64_t) ((5 * pmd / 2) / ggml_row_size(GGML_TYPE_Q8_0, ne0)) + 1;
    ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne0, ne1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne0, ne1);
    const size_t total = (ggml_backend_buft_get_alloc_size(buft, a) + gran - 1) / gran * gran;
    // A: one device granule, then host (longer than 2 PMD, so a huge page around its padding lies in this range);
    // B: alternating device / host pieces of PMD/8, as experts are (mbind moves a whole huge page with every range
    // that overlaps it, so it ends on the node of the last one: device or host pages of either tensor are misplaced)
    std::vector<ggml_backend_placed_range> ra = { { 0, gran, true }, { gran, total - gran, false } };
    std::vector<ggml_backend_placed_range> rb;
    const size_t piece = std::max(gran, pmd / 8 / gran * gran);
    for (size_t off = 0; off < total; off += piece) {
        rb.push_back({ off, std::min(piece, total - off), rb.size() % 2 == 0 });
    }
    api.fn_set(buft, a, ra.data(), ra.size());
    api.fn_set(buft, b, rb.data(), rb.size());
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    GGML_ASSERT(buf != nullptr);
    ggml_backend_tensor_memset(a, 1, 0, ggml_nbytes(a));
    ggml_backend_tensor_memset(b, 1, 0, ggml_nbytes(b));

    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    auto node_of = [](void * p) {
        int s = -1;
        syscall(SYS_move_pages, 0, 1, &p, nullptr, &s, 0);
        return s;
    };
    // far from the huge page candidates (near the end of A and the start of B)
    const int dev_node  = node_of(a->data);
    const int host_node = node_of((char *) a->data + gran);
    t.assert_true("device and host node differ", dev_node >= 0 && host_node >= 0 && dev_node != host_node);

    size_t n_pages = 0, n_wrong = 0;
    for (const auto & [tensor, ranges] : { std::make_pair(a, &ra), std::make_pair(b, &rb) }) {
        for (const auto & r : *ranges) {
            std::vector<void *> pages;
            for (size_t off = r.offset; off < std::min(r.offset + r.size, ggml_nbytes(tensor)); off += page) {
                pages.push_back((char *) tensor->data + off);
            }
            std::vector<int> status(pages.size(), -1);
            syscall(SYS_move_pages, 0, pages.size(), pages.data(), nullptr, status.data(), 0);
            for (int s : status) {
                n_wrong += s != (r.on_device ? dev_node : host_node);
            }
            n_pages += pages.size();
        }
    }
    std::string thp_kb = "?";
    {
        std::ifstream f("/proc/self/smaps_rollup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("AnonHugePages:", 0) == 0) {
                thp_kb = line.substr(14);
            }
        }
    }
    printf("  %zu ranges, %zu pages, %zu on the wrong node (device node %d, host node %d); process AnonHugePages:%s\n",
        ra.size() + rb.size(), n_pages, n_wrong, dev_node, host_node, thp_kb.c_str());
    t.assert_true("every page of A and B on the node of its range", n_wrong == 0);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    api.fn_free(buft);
}
#endif

int main(int argc, char ** argv) {
    testing t;
    t.verbose = argc > 1 && std::string(argv[1]) == "-v";
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        for (auto kind : { GGML_BACKEND_PLACED_NUMA, GGML_BACKEND_PLACED_EGM }) {
            const std::string name = std::string(ggml_backend_dev_name(dev)) + (kind == GGML_BACKEND_PLACED_NUMA ? ".numa" : ".egm");
            t.test(name, [&](testing & t) { test_device(t, dev, kind); });
        }
#if defined(__linux__)
        t.test(std::string(ggml_backend_dev_name(dev)) + ".numa_thp", [&](testing & t) { test_thp(t, dev); });
#endif
    }
    return t.summary();
}
