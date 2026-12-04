// GH200 test of the CUDA MoE offload buffer type through the public API
// usage: moe_buft_test <auto|egm|numa|uvm> <gpu-up|gpu-down> <misaligned|aligned>
// exit code 0 = all checks passed
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>
#include <sys/syscall.h>

static int n_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); printf(__VA_ARGS__); printf("\n"); n_fail++; } } while (0)

static std::vector<bool> g_on_gpu;

static bool placement_cb(const ggml_tensor * t, bool * on_gpu, void *) {
    if (strcmp(t->name, "W") != 0) {
        return false;
    }
    for (size_t e = 0; e < g_on_gpu.size(); ++e) {
        on_gpu[e] = g_on_gpu[e];
    }
    return true;
}

static std::vector<int> expert_nodes(const ggml_tensor * W) {
    const long pg = sysconf(_SC_PAGESIZE);
    const int64_t E = W->ne[2];
    std::vector<void *> pages(E);
    std::vector<int> status(E, -100);
    for (int64_t e = 0; e < E; ++e) {
        const uintptr_t mid = (uintptr_t) W->data + e * W->nb[2] + W->nb[2] / 2;
        pages[e] = (void *) (mid / pg * pg);
    }
    long r = syscall(SYS_move_pages, 0, (unsigned long) E, pages.data(), nullptr, status.data(), 0);
    if (r != 0) {
        perror("move_pages");
    }
    return status;
}

static void print_nodes(const char * what, const std::vector<int> & nodes) {
    printf("%s: expert page nodes:", what);
    for (size_t e = 0; e < nodes.size(); ++e) {
        printf(" %zu:%s%d", e, g_on_gpu[e] ? "G" : "C", nodes[e]);
    }
    printf("\n");
}

static void check_nodes(const std::vector<int> & nodes, const char * when) {
    int gpu_node = -1, cpu_node = -1;
    for (size_t e = 0; e < nodes.size(); ++e) {
        int & ref = g_on_gpu[e] ? gpu_node : cpu_node;
        if (ref == -1) {
            ref = nodes[e];
        }
        CHECK(nodes[e] == ref && nodes[e] >= 0, "%s: expert %zu (%s) on node %d, expected %d", when, e, g_on_gpu[e] ? "GPU" : "CPU", nodes[e], ref);
    }
    CHECK(gpu_node != cpu_node, "%s: GPU and CPU experts on the same node %d", when, gpu_node);
    printf("%s: GPU experts on node %d, CPU experts on node %d\n", when, gpu_node, cpu_node);
}

int main(int argc, char ** argv) {
    const std::string backend_s  = argc > 1 ? argv[1] : "auto";
    const std::string rounding_s = argc > 2 ? argv[2] : "gpu-up";
    const std::string shape_s    = argc > 3 ? argv[3] : "misaligned";
    printf("=== moe_buft_test backend=%s rounding=%s shape=%s\n", backend_s.c_str(), rounding_s.c_str(), shape_s.c_str());

    ggml_cuda_moe_offload_params mp = {};
    mp.backend  = backend_s == "egm" ? GGML_CUDA_MOE_OFFLOAD_BACKEND_EGM : backend_s == "numa" ? GGML_CUDA_MOE_OFFLOAD_BACKEND_NUMA :
                  backend_s == "uvm" ? GGML_CUDA_MOE_OFFLOAD_BACKEND_UVM : GGML_CUDA_MOE_OFFLOAD_BACKEND_AUTO;
    mp.rounding = rounding_s == "gpu-down" ? GGML_CUDA_MOE_OFFLOAD_ROUNDING_GPU_DOWN : GGML_CUDA_MOE_OFFLOAD_ROUNDING_GPU_UP;
    mp.placement = placement_cb;

    // misaligned: F16 [1000, 100, 16], slab 200000 bytes (not a multiple of 64 KiB or 2 MiB)
    // aligned:    F16 [1024, 1024, 8], slab 2 MiB
    const bool aligned = shape_s == "aligned";
    const int64_t K = aligned ? 1024 : 1000;
    const int64_t M = aligned ? 1024 : 100;
    const int64_t E = aligned ? 8 : 16;
    g_on_gpu.assign(E, false);
    for (int e : {0, 3, 4, 5, 9, 15}) {
        if (e < E) {
            g_on_gpu[e] = true;
        }
    }

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        printf("FAIL no GPU device\n");
        return 1;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn_new  = (ggml_backend_cuda_moe_offload_buft_new_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_offload_buft_new");
    auto fn_free = (ggml_backend_cuda_moe_offload_buft_free_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_offload_buft_free");
    CHECK(fn_new && fn_free, "proc address");
    if (!fn_new || !fn_free) {
        return 1;
    }
    ggml_backend_buffer_type_t moe_buft = fn_new(dev, &mp);
    CHECK(moe_buft != nullptr, "buft_new");
    printf("buffer type: %s\n", ggml_backend_buft_name(moe_buft));

    size_t free0, total0;
    ggml_backend_dev_memory(dev, &free0, &total0);

    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w   = ggml_init(ip);
    ggml_context * ctx_ref = ggml_init(ip);
    ggml_tensor * W     = ggml_new_tensor_3d(ctx_w,   GGML_TYPE_F16, K, M, E);
    ggml_tensor * W_ref = ggml_new_tensor_3d(ctx_ref, GGML_TYPE_F16, K, M, E);
    ggml_set_name(W, "W");
    ggml_set_name(W_ref, "W_ref");

    const size_t est = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx_w, moe_buft);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, moe_buft);
    if (!buf) {
        printf("allocation failed (expected only for forced egm on a misaligned shape)\n");
        printf("RESULT %s: %s\n", backend_s.c_str(), (backend_s == "egm" && !aligned) ? "PASS (expected failure)" : "FAIL");
        return (backend_s == "egm" && !aligned) ? 0 : 1;
    }
    ggml_backend_buffer_t buf_ref = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ref, ggml_backend_dev_buffer_type(dev));

    size_t free1, total1;
    ggml_backend_dev_memory(dev, &free1, &total1);
    size_t n_gpu_exp = 0;
    for (bool b : g_on_gpu) n_gpu_exp += b;
    printf("slab = %zu bytes, total = %zu bytes, GPU experts %zu/%lld, estimated GPU bytes %zu, requested GPU bytes %zu\n",
        W->nb[2], ggml_nbytes(W), n_gpu_exp, (long long) E, est, n_gpu_exp * W->nb[2]);
    printf("device free memory: before %.1f MiB, after (+ref buffer of %.1f MiB) %.1f MiB, delta %.1f MiB\n",
        free0 / 1048576.0, ggml_nbytes(W_ref) / 1048576.0, free1 / 1048576.0, ((double) free0 - (double) free1) / 1048576.0);

    // CPU write -> read back
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<ggml_fp16_t> h(ggml_nelements(W));
    for (auto & v : h) v = ggml_fp32_to_fp16(dist(rng));
    ggml_backend_tensor_set(W,     h.data(), 0, ggml_nbytes(W));
    ggml_backend_tensor_set(W_ref, h.data(), 0, ggml_nbytes(W_ref));
    std::vector<ggml_fp16_t> back(h.size());
    ggml_backend_tensor_get(W, back.data(), 0, ggml_nbytes(W));
    CHECK(memcmp(back.data(), h.data(), ggml_nbytes(W)) == 0, "read back differs");

    const bool page_check = backend_s == "numa" || (backend_s == "auto" && !aligned);
    if (page_check) {
        const auto nodes = expert_nodes(W);
        print_nodes("after load", nodes);
        check_nodes(nodes, "after load");
    } else {
        print_nodes("after load (info only)", expert_nodes(W));
    }

    // mul_mat_id on the GPU: offloaded vs normal CUDA buffer, must be identical
    for (int64_t T : {1, 8, 128}) {
        const int64_t n_used = 4;
        ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_g = ggml_init(gp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, K, n_used, T);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, n_used, T);
        ggml_set_input(x);
        ggml_set_input(ids);
        ggml_tensor * out     = ggml_mul_mat_id(ctx_g, W,     x, ids);
        ggml_tensor * out_ref = ggml_mul_mat_id(ctx_g, W_ref, x, ids);
        ggml_set_output(out);
        ggml_set_output(out_ref);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, out_ref);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf), "gallocr");

        std::vector<float> hx(ggml_nelements(x));
        for (auto & v : hx) v = dist(rng);
        std::vector<int32_t> hids(n_used * T);
        for (int64_t t = 0; t < T; ++t) for (int64_t j = 0; j < n_used; ++j) hids[t * n_used + j] = (int32_t) ((t + j * (E / n_used)) % E);
        ggml_backend_tensor_set(x, hx.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(ids, hids.data(), 0, ggml_nbytes(ids));

        const int n_iter = T == 128 ? 200 : 1;
        for (int it = 0; it < n_iter; ++it) {
            CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "compute");
        }
        std::vector<float> a(ggml_nelements(out)), b(ggml_nelements(out_ref));
        ggml_backend_tensor_get(out, a.data(), 0, ggml_nbytes(out));
        ggml_backend_tensor_get(out_ref, b.data(), 0, ggml_nbytes(out_ref));
        const bool same = memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        double max_abs = 0;
        for (size_t i = 0; i < a.size(); ++i) max_abs = std::max(max_abs, (double) std::abs(a[i] - b[i]));
        CHECK(same, "T=%lld: mul_mat_id differs, max abs diff %g", (long long) T, max_abs);
        printf("mul_mat_id T=%lld x%d: %s (max abs diff %g)\n", (long long) T, n_iter, same ? "identical" : "DIFFERENT", max_abs);

        ggml_gallocr_free(galloc);
        ggml_free(ctx_g);
    }

    if (page_check) {
        const auto nodes = expert_nodes(W);
        print_nodes("after 200 GPU passes", nodes);
        check_nodes(nodes, "after 200 GPU passes");
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf_ref);

    // alloc/free loop: device memory must come back
    size_t free2, total2;
    ggml_backend_dev_memory(dev, &free2, &total2);
    for (int i = 0; i < 20; ++i) {
        ggml_context * c = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_F16, K, M, E);
        ggml_set_name(t, "W");
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, moe_buft);
        CHECK(b != nullptr, "loop alloc %d", i);
        ggml_backend_buffer_free(b);
        ggml_free(c);
    }
    size_t free3, total3;
    ggml_backend_dev_memory(dev, &free3, &total3);
    printf("device free memory before/after 20 alloc/free: %.1f / %.1f MiB\n", free2 / 1048576.0, free3 / 1048576.0);
    CHECK(free3 + 64 * 1048576 >= free2, "device memory leak: %.1f MiB", ((double) free2 - (double) free3) / 1048576.0);

    fn_free(moe_buft);
    ggml_free(ctx_w);
    ggml_free(ctx_ref);
    ggml_backend_free(be);

    printf("RESULT %s/%s/%s: %s (%d failures)\n", backend_s.c_str(), rounding_s.c_str(), shape_s.c_str(), n_fail ? "FAIL" : "PASS", n_fail);
    return n_fail ? 1 : 0;
}
