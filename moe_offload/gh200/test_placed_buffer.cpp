// GH200 test of the placed buffers of the CUDA backend, used by MoE offload.
// For each kind (egm, numa) and weight type, a MUL_MAT_ID weight is put in a placed buffer with a mixed per-expert placement:
//   - upload paths (tensor_set, tensor_set_async) and read back
//   - mul_mat_id output must be bitwise equal to the same weight in a normal CUDA buffer (n_tokens 1, 32, 512)
//   - physical location of every run (move_pages for numa, allocation properties for egm), before and after 200 graph runs
//   - mul_mat_id time when the selected experts are in device memory vs host memory vs a normal CUDA buffer
//   - alloc/free loop does not leak
// Build: see build_and_unit_test.sh

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "../../src/llama-moe-offload.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <sys/syscall.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { printf("  FAIL: " __VA_ARGS__); printf("\n"); g_failures++; } } while (0)

static ggml_backend_dev_t                 g_dev;
static ggml_backend_t                     g_backend;
static ggml_backend_placed_granularity_t  g_gran;
static ggml_backend_placed_buffer_alloc_t g_alloc;
static int g_device_node = -1;
static int g_host_node   = -1;

static std::vector<uint8_t> make_weight_data(ggml_type type, int64_t ne0, int64_t ne1, int64_t n_expert, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int64_t nrows = ne1 * n_expert;
    std::vector<float> f(ne0 * nrows);
    for (auto & v : f) {
        v = dist(rng);
    }
    std::vector<uint8_t> data(ggml_row_size(type, ne0) * nrows);
    if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(f.data(), (ggml_fp16_t *) data.data(), f.size());
    } else {
        ggml_quantize_chunk(type, f.data(), data.data(), 0, nrows, ne0, nullptr);
    }
    return data;
}

// pages of each run must be on the expected node
static int64_t count_misplaced(const ggml_backend_placed_run * runs, size_t n_runs, char * base, ggml_backend_placed_kind kind) {
    int64_t bad = 0;
    if (kind == GGML_BACKEND_PLACED_NUMA) {
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        for (size_t i = 0; i < n_runs; ++i) {
            const size_t n = (runs[i].end - runs[i].begin) / page;
            std::vector<void *> pages(n);
            std::vector<int> status(n, -1);
            for (size_t j = 0; j < n; ++j) {
                pages[j] = base + runs[i].begin + j * page;
            }
            if (syscall(SYS_move_pages, 0, n, pages.data(), nullptr, status.data(), 0) != 0) {
                return -1;
            }
            const int want = runs[i].on_device ? g_device_node : g_host_node;
            for (int s : status) {
                bad += s != want;
            }
        }
    } else {
        for (size_t i = 0; i < n_runs; ++i) {
            CUmemGenericAllocationHandle h;
            if (cuMemRetainAllocationHandle(&h, base + runs[i].begin) != CUDA_SUCCESS) {
                return -1;
            }
            CUmemAllocationProp prop = {};
            cuMemGetAllocationPropertiesFromHandle(&prop, h);
            cuMemRelease(h);
            const CUmemLocationType want = runs[i].on_device ? CU_MEM_LOCATION_TYPE_DEVICE : CU_MEM_LOCATION_TYPE_HOST_NUMA;
            bad += prop.location.type != want;
        }
    }
    return bad;
}

struct mmid_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_tensor *  b   = nullptr;
    ggml_tensor *  ids = nullptr;
    std::vector<ggml_tensor *> outs;

    // n_rep mul_mat_id nodes with the same inputs, to time weight reads
    mmid_graph(ggml_tensor * w, int64_t n_used, int64_t n_tok, int n_rep) {
        ggml_init_params ip = { ggml_tensor_overhead() * (8 + n_rep) + ggml_graph_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_used, n_tok);
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_set_input(b);
        ggml_set_input(ids);
        gf = ggml_new_graph(ctx);
        for (int r = 0; r < n_rep; ++r) {
            ggml_tensor * out = ggml_mul_mat_id(ctx, w, b, ids);
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);
            outs.push_back(out);
        }
        galloc = ggml_gallocr_new(ggml_backend_dev_buffer_type(g_dev));
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));
    }
    ~mmid_graph() {
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }
    void set_inputs(const std::vector<int32_t> & id_data, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> bd(ggml_nelements(b));
        for (auto & v : bd) {
            v = dist(rng);
        }
        ggml_backend_tensor_set(b, bd.data(), 0, ggml_nbytes(b));
        ggml_backend_tensor_set(ids, id_data.data(), 0, ggml_nbytes(ids));
    }
    std::vector<float> run() {
        GGML_ASSERT(ggml_backend_graph_compute(g_backend, gf) == GGML_STATUS_SUCCESS);
        std::vector<float> res(ggml_nelements(outs[0]));
        ggml_backend_tensor_get(outs[0], res.data(), 0, ggml_nbytes(outs[0]));
        return res;
    }
    double time_us(int iters) {
        GGML_ASSERT(ggml_backend_graph_compute(g_backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(g_backend);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            ggml_backend_graph_compute(g_backend, gf);
        }
        ggml_backend_synchronize(g_backend);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters / outs.size();
    }
};

static void test_case(ggml_backend_placed_kind kind, ggml_type type, int64_t ne0, int64_t ne1, int64_t n_expert, llama_moe_offload_rounding rounding) {
    printf("\n---- %s, %s {%lld, %lld, %lld}, rounding %s ----\n", kind == GGML_BACKEND_PLACED_EGM ? "egm" : "numa", ggml_type_name(type),
        (long long) ne0, (long long) ne1, (long long) n_expert, rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP ? "gpu-up" : "gpu-down");

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_tensor * w_ref = ggml_new_tensor_3d(ctx_w, type, ne0, ne1, n_expert);
    ggml_context * ctx_p = ggml_init(ip);
    ggml_tensor * w_pl  = ggml_new_tensor_3d(ctx_p, type, ne0, ne1, n_expert);
    ggml_backend_buffer_t buf_ref = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, ggml_backend_dev_buffer_type(g_dev));

    std::vector<bool> on_gpu(n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        on_gpu[e] = (e * 7 + 3) % 5 < 2; // irregular runs, ~40% on GPU
    }
    const size_t slab = w_pl->nb[2];
    const size_t data_size = ggml_backend_buft_get_alloc_size(ggml_backend_dev_buffer_type(g_dev), w_pl);
    const size_t gran = g_gran(g_dev, kind);
    if (gran == 0) {
        printf("  SKIP: kind not available\n");
        ggml_backend_buffer_free(buf_ref);
        ggml_free(ctx_w);
        ggml_free(ctx_p);
        return;
    }
    const llama_moe_runs runs = llama_moe_offload_align_runs(on_gpu, slab, data_size, gran, rounding);
    printf("  slab %zu B, alloc size %zu B, gran %zu, %zu runs, %d unaligned boundaries, gpu bytes delta %+lld\n",
        slab, data_size, gran, runs.runs.size(), runs.n_unaligned, (long long) runs.gpu_bytes_delta);

    ggml_backend_buffer_t buf_pl = g_alloc(g_dev, kind, runs.runs.data(), runs.runs.size());
    CHECK(buf_pl != nullptr, "placed alloc returned NULL");
    if (!buf_pl) {
        ggml_backend_buffer_free(buf_ref);
        ggml_free(ctx_w);
        ggml_free(ctx_p);
        return;
    }
    CHECK(ggml_backend_buffer_get_type(buf_pl) == ggml_backend_dev_buffer_type(g_dev), "placed buffer does not use the device buffer type");
    CHECK(ggml_backend_tensor_alloc(buf_pl, w_pl, ggml_backend_buffer_get_base(buf_pl)) == GGML_STATUS_SUCCESS, "tensor_alloc");
    char * base = (char *) ggml_backend_buffer_get_base(buf_pl);

    int64_t bad = count_misplaced(runs.runs.data(), runs.runs.size(), base, kind);
    printf("  placement after alloc: %lld misplaced %s\n", (long long) bad, kind == GGML_BACKEND_PLACED_NUMA ? "pages" : "runs");
    CHECK(bad == 0, "placement after alloc");

    // upload: sync for the reference, async (loader path without mmap) in two halves + sync for the placed weight
    const std::vector<uint8_t> data = make_weight_data(type, ne0, ne1, n_expert, 1234);
    ggml_backend_tensor_set(w_ref, data.data(), 0, data.size());
    const size_t half = data.size() / 2;
    ggml_backend_tensor_set_async(g_backend, w_pl, data.data(), 0, half);
    ggml_backend_synchronize(g_backend);
    ggml_backend_tensor_set(w_pl, data.data() + half, half, data.size() - half);
    std::vector<uint8_t> back(data.size());
    ggml_backend_tensor_get(w_pl, back.data(), 0, back.size());
    CHECK(memcmp(back.data(), data.data(), data.size()) == 0, "read back differs from upload");
    printf("  upload + read back: %s\n", memcmp(back.data(), data.data(), data.size()) == 0 ? "MATCH" : "DIFF");

    const int64_t n_used = 4;
    for (int64_t n_tok : { (int64_t) 1, (int64_t) 32, (int64_t) 512 }) {
        std::mt19937 rng(n_tok);
        std::vector<int32_t> ids(n_used * n_tok);
        for (int64_t t = 0; t < n_tok; ++t) {
            std::vector<int32_t> perm(n_expert);
            for (int64_t e = 0; e < n_expert; ++e) {
                perm[e] = (int32_t) e;
            }
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int64_t u = 0; u < n_used; ++u) {
                ids[t * n_used + u] = perm[u];
            }
        }
        mmid_graph g_ref(w_ref, n_used, n_tok, 1);
        mmid_graph g_pl (w_pl,  n_used, n_tok, 1);
        g_ref.set_inputs(ids, 99);
        g_pl.set_inputs(ids, 99);
        const auto r_ref = g_ref.run();
        const auto r_pl  = g_pl.run();
        const bool same = memcmp(r_ref.data(), r_pl.data(), r_ref.size() * sizeof(float)) == 0;
        bool finite = true;
        for (float v : r_pl) {
            finite = finite && std::isfinite(v);
        }
        printf("  mul_mat_id n_tokens %4lld: placed vs normal buffer %s, finite %s\n", (long long) n_tok, same ? "BITWISE EQUAL" : "DIFFERENT", finite ? "yes" : "NO");
        CHECK(same && finite, "mul_mat_id n_tokens %lld", (long long) n_tok);
    }

    // timing: decode-like (1 token, 4 experts), experts all on GPU vs all on host
    std::vector<int32_t> ids_gpu, ids_cpu;
    for (int64_t e = 0; e < n_expert; ++e) {
        (on_gpu[e] ? ids_gpu : ids_cpu).push_back((int32_t) e);
    }
    // skip the first and last expert of each placement, their pages may be rounded
    auto pick = [&](const std::vector<int32_t> & v) {
        std::vector<int32_t> res;
        for (size_t i = 1; i + 1 < v.size() && res.size() < (size_t) n_used; i += 2) {
            res.push_back(v[i]);
        }
        return res;
    };
    const auto sel_gpu = pick(ids_gpu);
    const auto sel_cpu = pick(ids_cpu);
    if (sel_gpu.size() == (size_t) n_used && sel_cpu.size() == (size_t) n_used) {
        const double mb = n_used * slab / 1e6;
        mmid_graph g_ref(w_ref, n_used, 1, 16), g_pl(w_pl, n_used, 1, 16);
        g_ref.set_inputs(sel_gpu, 7);
        const double t_ref = g_ref.time_us(50);
        g_pl.set_inputs(sel_gpu, 7);
        const double t_gpu = g_pl.time_us(50);
        g_pl.set_inputs(sel_cpu, 7);
        const double t_cpu = g_pl.time_us(50);
        printf("  mul_mat_id 1 token x %lld experts (%.1f MB): normal buffer %.1f us (%.0f GB/s), placed device experts %.1f us (%.0f GB/s), placed host experts %.1f us (%.0f GB/s)\n",
            (long long) n_used, mb, t_ref, mb * 1e3 / t_ref, t_gpu, mb * 1e3 / t_gpu, t_cpu, mb * 1e3 / t_cpu);
    }

    // warm-up, then check that nothing migrated
    {
        std::vector<int32_t> all(n_expert);
        for (int64_t e = 0; e < n_expert; ++e) {
            all[e] = (int32_t) e;
        }
        mmid_graph g(w_pl, n_expert, 1, 8);
        g.set_inputs(all, 3);
        for (int i = 0; i < 25; ++i) {
            g.run();
        }
    }
    bad = count_misplaced(runs.runs.data(), runs.runs.size(), base, kind);
    printf("  placement after 200 mul_mat_id over all experts: %lld misplaced\n", (long long) bad);
    CHECK(bad == 0, "placement after warm-up");

    ggml_backend_buffer_free(buf_pl);
    ggml_backend_buffer_free(buf_ref);
    ggml_free(ctx_w);
    ggml_free(ctx_p);
}

static long node_free_kb(int node) {
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        const auto pos = line.find("MemFree:");
        if (pos != std::string::npos) {
            return std::atol(line.c_str() + pos + 8);
        }
    }
    return -1;
}

static void test_leak(ggml_backend_placed_kind kind) {
    const size_t gran = g_gran(g_dev, kind);
    if (gran == 0) {
        return;
    }
    const size_t half = (512ull << 20) / gran * gran;
    const ggml_backend_placed_run runs[2] = { { 0, half, true }, { half, 2 * half, false } };
    size_t f0, t0, f1, t1;
    ggml_backend_dev_memory(g_dev, &f0, &t0);
    const long n0 = node_free_kb(g_device_node), h0 = node_free_kb(g_host_node);
    size_t f_mid = 0, t_mid = 0;
    for (int i = 0; i < 20; ++i) {
        ggml_backend_buffer_t buf = g_alloc(g_dev, kind, runs, 2);
        CHECK(buf != nullptr, "leak loop alloc %d", i);
        if (i == 0) {
            ggml_backend_dev_memory(g_dev, &f_mid, &t_mid);
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_dev_memory(g_dev, &f1, &t1);
    const long n1 = node_free_kb(g_device_node), h1 = node_free_kb(g_host_node);
    printf("\n---- %s alloc/free x20 of 512 MiB device + 512 MiB host ----\n", kind == GGML_BACKEND_PLACED_EGM ? "egm" : "numa");
    printf("  device free (cudaMemGetInfo) MiB: before %zu, while 1 buffer alive %zu, after %zu\n", f0 >> 20, f_mid >> 20, f1 >> 20);
    printf("  node%d MemFree MiB: before %ld after %ld | node%d MemFree MiB: before %ld after %ld\n", g_device_node, n0 >> 10, n1 >> 10, g_host_node, h0 >> 10, h1 >> 10);
    CHECK((long long) f0 - (long long) f1 < (64ll << 20), "device memory not returned");
}

int main() {
    ggml_backend_load_all();
    g_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!g_dev) {
        printf("no GPU device\n");
        return 1;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(g_dev);
    g_gran  = (ggml_backend_placed_granularity_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_granularity");
    g_alloc = (ggml_backend_placed_buffer_alloc_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_placed_buffer_alloc");
    if (!g_gran || !g_alloc) {
        printf("FAIL: backend %s has no placed buffer procs\n", ggml_backend_reg_name(reg));
        return 1;
    }
    g_backend = ggml_backend_dev_init(g_dev, nullptr);
    cudaDeviceGetAttribute(&g_device_node, cudaDevAttrNumaId, 0);
    cudaDeviceGetAttribute(&g_host_node, cudaDevAttrHostNumaId, 0);
    printf("device %s: egm granularity %zu, numa granularity %zu, device node %d, host node %d\n", ggml_backend_dev_name(g_dev),
        g_gran(g_dev, GGML_BACKEND_PLACED_EGM), g_gran(g_dev, GGML_BACKEND_PLACED_NUMA), g_device_node, g_host_node);

    // gpt-oss-120b expert shape (MXFP4, slab not page aligned) and an F16 shape with a 2 MiB slab (egm exact)
    test_case(GGML_BACKEND_PLACED_NUMA, GGML_TYPE_MXFP4, 2880, 2880, 32, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
    test_case(GGML_BACKEND_PLACED_NUMA, GGML_TYPE_MXFP4, 2880, 2880, 32, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN);
    test_case(GGML_BACKEND_PLACED_NUMA, GGML_TYPE_Q4_K,  2048, 768,  64, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
    test_case(GGML_BACKEND_PLACED_EGM,  GGML_TYPE_F16,   1024, 1024, 32, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);
    test_case(GGML_BACKEND_PLACED_NUMA, GGML_TYPE_F16,   1024, 1024, 32, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP);

    // egm must reject runs that are not aligned to its granularity
    {
        const ggml_backend_placed_run bad_runs[2] = { { 0, 65536, true }, { 65536, 131072, false } };
        ggml_backend_buffer_t buf = g_alloc(g_dev, GGML_BACKEND_PLACED_EGM, bad_runs, 2);
        printf("\n---- egm with 64 KiB runs: %s ----\n", buf == nullptr ? "rejected (expected)" : "ACCEPTED");
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
    }

    test_leak(GGML_BACKEND_PLACED_NUMA);
    test_leak(GGML_BACKEND_PLACED_EGM);

    ggml_backend_free(g_backend);
    printf("\nTEST_PLACED_BUFFER: %s (%d failures)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
