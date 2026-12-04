// GPU test of the placed buffers: mul_mat_id with expert weights in a placed buffer must give the same bits as with a normal CUDA buffer.
// Also checks where the pages are (move_pages for numa, VMM allocation properties for egm) and that buffers are freed.
// build: see moe_offload/gh200/step2_build_test.sh
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "llama-moe-offload.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL: " __VA_ARGS__); printf("\n"); n_fail++; } } while (0)

static long vm_rss_kib() {
    std::ifstream f("/proc/self/status");
    std::string k;
    long v = -1;
    while (f >> k) {
        if (k == "VmRSS:") { f >> v; break; }
    }
    return v;
}

static size_t dev_used() {
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    return tot - fr;
}

struct weights {
    int64_t K, N, E;
    ggml_type type;
    std::vector<uint8_t> data;
};

static weights make_weights(ggml_type type, int64_t K, int64_t N, int64_t E, uint32_t seed) {
    weights w { K, N, E, type, {} };
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> f(K * N);
    const size_t row = ggml_row_size(type, K);
    w.data.resize(row * N * E);
    for (int64_t e = 0; e < E; e++) {
        for (auto & v : f) v = nd(rng);
        ggml_quantize_chunk(type, f.data(), w.data.data() + e * row * N, 0, N, K, nullptr);
    }
    return w;
}

// runs out = mul_mat_id(W, x, ids) on the CUDA backend, returns the output bytes and the mean time per run
static std::vector<float> run_mmid(ggml_backend_t backend, ggml_tensor * W, int64_t n_used, int64_t n_tokens, int n_iter, double * ms) {
    const int64_t K = W->ne[0], E = W->ne[2];
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * out = ggml_mul_mat_id(ctx, W, x, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(galloc, gf);

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> xv(K * n_used * n_tokens);
    for (auto & v : xv) v = nd(rng);
    std::vector<int32_t> iv(n_used * n_tokens);
    for (int64_t t = 0; t < n_tokens; t++) {
        for (int64_t u = 0; u < n_used; u++) {
            iv[t * n_used + u] = (int32_t) ((t * 3 + u * 5) % E); // distinct within a token when n_used <= E and 5 is coprime to E
        }
    }
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));

    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iter; i++) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    auto t1 = std::chrono::steady_clock::now();
    *ms = n_iter > 0 ? std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iter : 0.0;

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return res;
}

static const char * be_name(ggml_cuda_placed_backend b) {
    return b == GGML_CUDA_PLACED_EGM ? "egm" : b == GGML_CUDA_PLACED_NUMA ? "numa" : "uvm";
}

int main() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg) { printf("FAIL: no CUDA backend\n"); return 1; }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    auto info_fn  = (ggml_backend_cuda_placed_info_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_placed_info");
    auto alloc_fn = (ggml_backend_cuda_placed_alloc_buffer_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_placed_alloc_buffer");
    if (!info_fn || !alloc_fn) { printf("FAIL: placed buffer functions not found\n"); return 1; }

    ggml_cuda_placed_info info = {};
    info_fn(buft, &info);
    printf("info: device %d egm %d numa %d uvm %d egm_gran %zu page %zu gpu_node %d cpu_node %d\n",
           info.device, info.egm, info.numa, info.uvm, info.egm_gran, info.page_size, info.gpu_numa_node, info.cpu_numa_node);

    // gpt-oss-120b expert tensor shape, fewer experts: the slab is 4406400 B
    const int64_t K = 2880, N = 2880, E = 8;
    const weights w = make_weights(GGML_TYPE_MXFP4, K, N, E, 1);
    const std::vector<bool> pattern = { true, false, false, true, true, false, true, false };

    ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * ctx_ref = ggml_init(ip);
    ggml_tensor * Wr = ggml_new_tensor_3d(ctx_ref, w.type, K, N, E);
    ggml_backend_buffer_t buf_ref = ggml_backend_alloc_ctx_tensors(ctx_ref, backend);
    ggml_backend_tensor_set(Wr, w.data.data(), 0, w.data.size());

    struct shape { int64_t n_used, n_tokens; };
    const shape shapes[] = { { 4, 1 }, { 4, 8 }, { 4, 64 }, { 4, 512 } };
    std::vector<std::vector<float>> ref_out;
    for (const auto & s : shapes) {
        double ms;
        ref_out.push_back(run_mmid(backend, Wr, s.n_used, s.n_tokens, 0, &ms));
    }

    const ggml_cuda_placed_backend backends[] = { GGML_CUDA_PLACED_NUMA, GGML_CUDA_PLACED_EGM, GGML_CUDA_PLACED_UVM };
    for (ggml_cuda_placed_backend be : backends) {
        const bool avail = be == GGML_CUDA_PLACED_EGM ? info.egm : be == GGML_CUDA_PLACED_NUMA ? info.numa : info.uvm;
        if (!avail) {
            printf("== %s: not available, skipped\n", be_name(be));
            continue;
        }
        for (auto rounding : { LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP, LLAMA_MOE_OFFLOAD_ROUNDING_GPU_DOWN }) {
            ggml_context * ctx_p = ggml_init(ip);
            ggml_tensor * Wp = ggml_new_tensor_3d(ctx_p, w.type, K, N, E);
            const size_t slab  = Wp->nb[2];
            const size_t gran  = be == GGML_CUDA_PLACED_EGM ? info.egm_gran : info.page_size;
            const size_t total = (ggml_backend_buft_get_alloc_size(buft, Wp) + gran - 1) / gran * gran;
            const auto runs = llama_moe_offload_align_runs(llama_moe_offload_expert_runs(pattern, slab), total, gran, rounding);
            std::vector<size_t> begins;
            std::unique_ptr<bool[]> gpus(new bool[runs.size()]);
            for (size_t i = 0; i < runs.size(); i++) { begins.push_back(runs[i].begin); gpus[i] = runs[i].gpu; }

            const size_t used0 = dev_used();
            ggml_backend_buffer_t pb = alloc_fn(buft, be, total, (int) runs.size(), begins.data(), gpus.get());
            CHECK(pb != nullptr, "%s: alloc failed", be_name(be));
            if (!pb) { ggml_free(ctx_p); continue; }
            CHECK(ggml_backend_buffer_get_type(pb) == buft, "%s: buffer type is not the CUDA buffer type", be_name(be));
            ggml_backend_tensor_alloc(pb, Wp, ggml_backend_buffer_get_base(pb));
            ggml_backend_tensor_set(Wp, w.data.data(), 0, w.data.size());

            std::vector<uint8_t> back(w.data.size());
            ggml_backend_tensor_get(Wp, back.data(), 0, back.size());
            CHECK(back == w.data, "%s: tensor_get after tensor_set differs", be_name(be));

            printf("== %s rounding %s: slab %zu gran %zu total %zu runs %zu, device memory delta %.1f MiB\n", be_name(be),
                   rounding == LLAMA_MOE_OFFLOAD_ROUNDING_GPU_UP ? "gpu-up" : "gpu-down", slab, gran, total, runs.size(), ((double) dev_used() - used0) / 1048576.0);
            for (const auto & r : runs) printf("   run [%zu, %zu) %s\n", r.begin, r.end, r.gpu ? "gpu" : "cpu");

            // where each expert's middle page is
            char * base = (char *) ggml_backend_buffer_get_base(pb);
            for (int64_t e = 0; e < E; e++) {
                char * p = base + e * slab + slab / 2;
                bool on_gpu = false;
                for (const auto & r : runs) if ((size_t)(p - base) >= r.begin && (size_t)(p - base) < r.end) on_gpu = r.gpu;
                if (be == GGML_CUDA_PLACED_NUMA) {
                    void * pg = (void *) ((uintptr_t) p & ~(uintptr_t) (info.page_size - 1));
                    int status = -100;
                    syscall(SYS_move_pages, 0, 1, &pg, nullptr, &status, 0);
                    const int want = on_gpu ? info.gpu_numa_node : info.cpu_numa_node;
                    CHECK(status == want, "numa: expert %lld page on node %d, expected %d", (long long) e, status, want);
                } else if (be == GGML_CUDA_PLACED_EGM) {
                    CUmemGenericAllocationHandle h;
                    if (cuMemRetainAllocationHandle(&h, p) == CUDA_SUCCESS) {
                        CUmemAllocationProp prop = {};
                        cuMemGetAllocationPropertiesFromHandle(&prop, h);
                        const int want = on_gpu ? CU_MEM_LOCATION_TYPE_DEVICE : CU_MEM_LOCATION_TYPE_HOST_NUMA;
                        CHECK((int) prop.location.type == want, "egm: expert %lld location type %d, expected %d", (long long) e, (int) prop.location.type, want);
                        cuMemRelease(h);
                    } else {
                        CHECK(false, "egm: cuMemRetainAllocationHandle failed for expert %lld", (long long) e);
                    }
                }
            }

            for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
                double ms;
                const auto out = run_mmid(backend, Wp, shapes[i].n_used, shapes[i].n_tokens, 0, &ms);
                const bool same = out.size() == ref_out[i].size() && memcmp(out.data(), ref_out[i].data(), out.size() * sizeof(float)) == 0;
                CHECK(same, "%s: mul_mat_id n_used %lld n_tokens %lld differs from the reference", be_name(be), (long long) shapes[i].n_used, (long long) shapes[i].n_tokens);
                printf("   mul_mat_id n_used %lld n_tokens %4lld: %s\n", (long long) shapes[i].n_used, (long long) shapes[i].n_tokens, same ? "identical" : "DIFFERENT");
            }

            if (be == GGML_CUDA_PLACED_NUMA) {
                int moved = 0;
                for (int64_t e = 0; e < E; e++) {
                    char * p = base + e * slab + slab / 2;
                    void * pg = (void *) ((uintptr_t) p & ~(uintptr_t) (info.page_size - 1));
                    int status = -100;
                    syscall(SYS_move_pages, 0, 1, &pg, nullptr, &status, 0);
                    const int want = pattern[e] ? info.gpu_numa_node : info.cpu_numa_node;
                    moved += status != want;
                }
                CHECK(moved == 0, "numa: %d expert pages moved after GPU reads", moved);
                printf("   pages moved after GPU reads: %d\n", moved);
            }

            ggml_backend_buffer_free(pb);
            ggml_free(ctx_p);
        }
    }

    // read speed of the experts: all in device memory vs all in host memory, decode-like shape
    {
        printf("== speed: 8 experts x 4.2 MiB, n_used 4, n_tokens 1 and 32\n");
        const std::vector<bool> all_cpu(E, false);
        for (ggml_cuda_placed_backend be : backends) {
            const bool avail = be == GGML_CUDA_PLACED_EGM ? info.egm : be == GGML_CUDA_PLACED_NUMA ? info.numa : info.uvm;
            if (!avail) continue;
            ggml_context * ctx_p = ggml_init(ip);
            ggml_tensor * Wp = ggml_new_tensor_3d(ctx_p, w.type, K, N, E);
            const size_t gran  = be == GGML_CUDA_PLACED_EGM ? info.egm_gran : info.page_size;
            const size_t total = (ggml_backend_buft_get_alloc_size(buft, Wp) + gran - 1) / gran * gran;
            size_t begin0 = 0;
            bool gpu0 = false;
            ggml_backend_buffer_t pb = alloc_fn(buft, be, total, 1, &begin0, &gpu0);
            if (!pb) { CHECK(false, "%s: all-CPU alloc failed", be_name(be)); ggml_free(ctx_p); continue; }
            ggml_backend_tensor_alloc(pb, Wp, ggml_backend_buffer_get_base(pb));
            ggml_backend_tensor_set(Wp, w.data.data(), 0, w.data.size());
            for (int64_t nt : { 1, 32 }) {
                double ms_ref, ms_cpu;
                run_mmid(backend, Wr, 4, nt, 50, &ms_ref);
                run_mmid(backend, Wp, 4, nt, 50, &ms_cpu);
                const double bytes = (double) std::min<int64_t>(E, 4 * nt) * Wp->nb[2];
                printf("   %s n_tokens %2lld: HBM %.3f ms (%.0f GB/s), host %.3f ms (%.0f GB/s)\n", be_name(be), (long long) nt,
                       ms_ref, bytes / ms_ref / 1e6, ms_cpu, bytes / ms_cpu / 1e6);
            }
            ggml_backend_buffer_free(pb);
            ggml_free(ctx_p);
        }
    }

    // allocation and free in a loop
    {
        const long rss0 = vm_rss_kib();
        const size_t dev0 = dev_used();
        for (int it = 0; it < 5; it++) {
            for (ggml_cuda_placed_backend be : backends) {
                const bool avail = be == GGML_CUDA_PLACED_EGM ? info.egm : be == GGML_CUDA_PLACED_NUMA ? info.numa : info.uvm;
                if (!avail) continue;
                const size_t gran = be == GGML_CUDA_PLACED_EGM ? info.egm_gran : info.page_size;
                const size_t total = 64 * gran;
                const size_t begins[2] = { 0, 32 * gran };
                const bool gpus[2] = { true, false };
                ggml_backend_buffer_t pb = alloc_fn(buft, be, total, 2, begins, gpus);
                if (pb) {
                    ggml_backend_buffer_clear(pb, 1);
                    ggml_backend_buffer_free(pb);
                }
            }
        }
        const long rss1 = vm_rss_kib();
        const size_t dev1 = dev_used();
        printf("== leak check: RSS %+ld KiB, device memory %+.1f MiB\n", rss1 - rss0, ((double) dev1 - dev0) / 1048576.0);
        CHECK(rss1 - rss0 < 64 * 1024 && (double) dev1 - dev0 < 64.0 * 1048576.0, "memory grew after alloc/free loop");
    }

    ggml_backend_buffer_free(buf_ref);
    ggml_free(ctx_ref);
    ggml_backend_free(backend);

    printf(n_fail ? "PLACED_BUFFER_TEST=FAIL (%d)\n" : "PLACED_BUFFER_TEST=PASS\n", n_fail);
    return n_fail ? 1 : 0;
}
