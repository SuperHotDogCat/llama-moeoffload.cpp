// Phase 1 feasibility probe for the MoE offload backends on GH200.
// Allocates small test buffers only; changes no system settings.
//
// Reports, for device 0 (or $PROBE_DEVICE):
//   * GPU-memory NUMA node, nearest host NUMA node, pageable/ATS attributes
//   * EGM (cuMemCreate HOST_NUMA) granularity and whether a mixed DEVICE+HOST_NUMA range works
//   * numa backend: mmap + mbind halves to the GPU node / CPU node, page placement via move_pages,
//     cudaMemcpy/cudaMemcpyAsync/cudaMemset into the range, GPU read correctness,
//     read bandwidth of HBM-backed vs CPU-backed pages, and whether pages migrate after GPU reads
//
// Build: nvcc -O2 -o probe_backends probe_backends.cu -lcuda  (see step1_env_check.sh for -D flags)

#include <cuda.h>
#include <cuda_runtime.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

static bool g_ok = true;

#define DRV(x)                                                                         \
    ([&]() -> bool {                                                                   \
        CUresult r_ = (x);                                                             \
        if (r_ != CUDA_SUCCESS) {                                                      \
            const char * s_ = nullptr;                                                 \
            cuGetErrorString(r_, &s_);                                                 \
            printf("  FAIL %s -> %d (%s)\n", #x, (int) r_, s_ ? s_ : "?");             \
            return false;                                                              \
        }                                                                              \
        return true;                                                                   \
    }())

#define RT(x)                                                                          \
    ([&]() -> bool {                                                                   \
        cudaError_t e_ = (x);                                                          \
        if (e_ != cudaSuccess) {                                                       \
            printf("  FAIL %s -> %d (%s)\n", #x, (int) e_, cudaGetErrorString(e_));    \
            (void) cudaGetLastError();                                                 \
            return false;                                                              \
        }                                                                              \
        return true;                                                                   \
    }())

__global__ void k_sum(const uint32_t * p, size_t n, unsigned long long * out) {
    unsigned long long acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        acc += p[i];
    }
    atomicAdd(out, acc);
}

static uint32_t pattern(size_t i) { return (uint32_t) (i * 2654435761u) ^ 0x5bd1e995u; }

static unsigned long long expected_sum(size_t n) {
    unsigned long long s = 0;
    for (size_t i = 0; i < n; ++i) s += pattern(i);
    return s;
}

static bool gpu_sum(const void * p, size_t bytes, unsigned long long * out, float * ms) {
    unsigned long long * d = nullptr;
    if (!RT(cudaMalloc(&d, sizeof(*d)))) return false;
    RT(cudaMemset(d, 0, sizeof(*d)));
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    k_sum<<<1024, 256>>>((const uint32_t *) p, bytes / 4, d);
    cudaEventRecord(b);
    bool ok = RT(cudaEventSynchronize(b)) && RT(cudaGetLastError());
    if (ms) cudaEventElapsedTime(ms, a, b);
    if (ok) ok = RT(cudaMemcpy(out, d, sizeof(*d), cudaMemcpyDeviceToHost));
    cudaFree(d);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ok;
}

// ---------------------------------------------------------------------------------------------
static void probe_egm(int dev, int host_numa) {
    printf("\n---- egm: cuMemCreate DEVICE + HOST_NUMA in one VA range ----\n");
#ifndef HAVE_HOST_NUMA_LOC
    printf("  SKIP: cuda.h lacks CU_MEM_LOCATION_TYPE_HOST_NUMA\n");
    (void) dev; (void) host_numa;
#else
    if (host_numa < 0) { printf("  SKIP: no host NUMA id\n"); return; }
    CUmemAllocationProp gp = {}, cp = {};
    gp.type = CU_MEM_ALLOCATION_TYPE_PINNED; gp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;    gp.location.id = dev;
    cp.type = CU_MEM_ALLOCATION_TYPE_PINNED; cp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; cp.location.id = host_numa;
    size_t gmin = 0, grec = 0, cmin = 0, crec = 0;
    DRV(cuMemGetAllocationGranularity(&gmin, &gp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    DRV(cuMemGetAllocationGranularity(&grec, &gp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    bool host_gran_ok = DRV(cuMemGetAllocationGranularity(&cmin, &cp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    DRV(cuMemGetAllocationGranularity(&crec, &cp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    printf("  granularity DEVICE min=%zu rec=%zu | HOST_NUMA(%d) min=%zu rec=%zu\n", gmin, grec, host_numa, cmin, crec);
    if (!host_gran_ok) { printf("  RESULT egm: UNAVAILABLE (HOST_NUMA granularity query failed)\n"); return; }

    const size_t gran = std::max(std::max(gmin, cmin), (size_t) 1);
    const size_t chunk = 16 * std::max(gran, (size_t) (2u << 20));   // 32 MiB-ish chunks
    const size_t total = 4 * chunk;                                  // G C G C
    CUdeviceptr base = 0;
    if (!DRV(cuMemAddressReserve(&base, total, gran, 0, 0))) { printf("  RESULT egm: FAIL reserve\n"); return; }
    bool ok = true;
    for (int i = 0; i < 4 && ok; ++i) {
        CUmemGenericAllocationHandle h;
        ok = DRV(cuMemCreate(&h, chunk, (i % 2 == 0) ? &gp : &cp, 0));
        if (!ok) break;
        ok = DRV(cuMemMap(base + i * chunk, chunk, 0, h, 0));
        DRV(cuMemRelease(h));
    }
    CUmemAccessDesc acc[2] = {};
    acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;    acc[0].location.id = dev;       acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; acc[1].location.id = host_numa; acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (ok) ok = DRV(cuMemSetAccess(base, total, acc, 1));
    if (ok) {
        std::vector<uint32_t> h(total / 4);
        for (size_t i = 0; i < h.size(); ++i) h[i] = pattern(i);
        ok = RT(cudaMemcpy((void *) base, h.data(), total, cudaMemcpyHostToDevice));
        unsigned long long s = 0; float ms = 0;
        if (ok) ok = gpu_sum((void *) base, total, &s, &ms);
        printf("  mixed G/C/G/C range %zu MiB: H2D memcpy %s, GPU sum %s\n", total >> 20, ok ? "ok" : "FAIL",
               ok && s == expected_sum(h.size()) ? "MATCH" : "MISMATCH");
        ok = ok && s == expected_sum(h.size());
        // bandwidth per chunk type
        for (int i = 0; i < 2 && ok; ++i) {
            float best = 1e30f;
            for (int r = 0; r < 5; ++r) { gpu_sum((void *) (base + i * chunk), chunk, &s, &ms); best = std::min(best, ms); }
            printf("  GPU read bw from %s chunk: %.1f GB/s\n", i == 0 ? "DEVICE" : "HOST_NUMA", chunk / best / 1e6);
        }
        // optional: CPU access to the HOST_NUMA chunks (needs an access descriptor for the host)
        CUresult r = cuMemSetAccess(base + chunk, chunk, &acc[1], 1);
        printf("  cuMemSetAccess(HOST_NUMA location) on a host chunk: %s (%d)\n", r == CUDA_SUCCESS ? "ok" : "rejected", (int) r);
        if (r == CUDA_SUCCESS) {
            volatile uint32_t * p = (volatile uint32_t *) (base + chunk);
            printf("  CPU read of host chunk: %s\n", p[0] == pattern(chunk / 4) ? "MATCH" : "MISMATCH");
        }
    }
    cuMemUnmap(base, total);
    cuMemAddressFree(base, total);
    printf("  RESULT egm: %s\n", ok ? "OK" : "FAIL");
    if (!ok) g_ok = false;
#endif
}

// ---------------------------------------------------------------------------------------------
static long sys_mbind(void * addr, size_t len, int mode, const unsigned long * mask, unsigned long maxnode, unsigned flags) {
    return syscall(SYS_mbind, addr, len, mode, mask, maxnode, flags);
}
static long sys_move_pages(unsigned long count, void ** pages, int * status) {
    return syscall(SYS_move_pages, 0, count, pages, nullptr, status, 0);
}

static std::map<int, size_t> node_hist(char * p, size_t bytes, size_t pg) {
    const size_t n = bytes / pg;
    std::vector<void *> pages(n);
    std::vector<int> st(n, -1);
    for (size_t i = 0; i < n; ++i) pages[i] = p + i * pg;
    std::map<int, size_t> h;
    if (sys_move_pages(n, pages.data(), st.data()) != 0) { printf("  move_pages failed: %s\n", strerror(errno)); return h; }
    for (int s : st) h[s]++;
    return h;
}
static void print_hist(const char * what, const std::map<int, size_t> & h) {
    printf("  %-34s", what);
    for (auto & [node, n] : h) printf(" node%d:%zu", node, n);
    printf("   (negative = -errno, e.g. -2 ENOENT not present, -14 EFAULT)\n");
}

static void probe_numa(int gpu_node, int cpu_node) {
    printf("\n---- numa: mmap + mbind(GPU node %d | CPU node %d), GPU access via ATS ----\n", gpu_node, cpu_node);
    if (gpu_node < 0 || cpu_node < 0) { printf("  SKIP: node ids unknown (set PROBE_GPU_NODE / PROBE_CPU_NODE)\n"); return; }
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    const size_t half = 512ull << 20, total = 2 * half;
    char * p = (char *) mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { printf("  mmap failed\n"); g_ok = false; return; }
    const unsigned long maxbits = 1024;
    unsigned long gm[maxbits / 64] = {}, cm[maxbits / 64] = {};
    gm[gpu_node / 64] |= 1ul << (gpu_node % 64);
    cm[cpu_node / 64] |= 1ul << (cpu_node % 64);
    bool ok = true;
    if (sys_mbind(p, half, MPOL_BIND, gm, maxbits + 1, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) { printf("  mbind GPU half: %s\n", strerror(errno)); ok = false; }
    if (sys_mbind(p + half, half, MPOL_BIND, cm, maxbits + 1, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) { printf("  mbind CPU half: %s\n", strerror(errno)); ok = false; }
    long r = sys_mbind(p + 4096 + (pg == 4096 ? 1 : 0), pg, MPOL_BIND, cm, maxbits + 1, 0);
    printf("  mbind with unaligned addr -> %s (expected EINVAL)\n", r == 0 ? "accepted" : strerror(errno));

    // first touch from the CPU so pages are allocated under the policy
    uint32_t * u = (uint32_t *) p;
    for (size_t i = 0; i < total / 4; ++i) u[i] = pattern(i);
    print_hist("after CPU first touch, GPU half:", node_hist(p, half, pg));
    print_hist("after CPU first touch, CPU half:", node_hist(p + half, half, pg));

    unsigned long long s = 0; float ms = 0;
    bool sum_ok = gpu_sum(p, total, &s, &ms) && s == expected_sum(total / 4);
    printf("  GPU kernel reads the mbind'ed range directly: %s\n", sum_ok ? "MATCH" : "FAIL/MISMATCH");
    ok = ok && sum_ok;

    float best[2] = {1e30f, 1e30f};
    for (int rep = 0; rep < 5; ++rep)
        for (int i = 0; i < 2; ++i) { gpu_sum(p + i * half, half, &s, &ms); best[i] = std::min(best[i], ms); }
    printf("  GPU read bw: HBM-node pages %.1f GB/s, CPU-node pages %.1f GB/s\n", half / best[0] / 1e6, half / best[1] / 1e6);

    // heavy GPU reading of the CPU half, then look for migration
    for (int rep = 0; rep < 200; ++rep) gpu_sum(p + half, half, &s, &ms);
    cudaDeviceSynchronize();
    print_hist("after 200 GPU passes, GPU half:", node_hist(p, half, pg));
    print_hist("after 200 GPU passes, CPU half:", node_hist(p + half, half, pg));

    // copy/memset paths used by the ggml CUDA buffer
    std::vector<uint32_t> src(half / 4);
    for (size_t i = 0; i < src.size(); ++i) src[i] = ~pattern(i);
    bool c1 = RT(cudaMemcpy(p + half, src.data(), half, cudaMemcpyHostToDevice));
    printf("  cudaMemcpy(H2D, pageable src) into CPU-node half: %s, data %s\n", c1 ? "ok" : "FAIL",
           c1 && memcmp(p + half, src.data(), half) == 0 ? "MATCH" : "MISMATCH");
    void * pinned = nullptr;
    bool c2 = RT(cudaMallocHost(&pinned, 64 << 20));
    if (c2) {
        memcpy(pinned, src.data(), 64 << 20);
        c2 = RT(cudaMemcpyAsync(p, pinned, 64 << 20, cudaMemcpyHostToDevice, cudaStreamPerThread)) &&
             RT(cudaStreamSynchronize(cudaStreamPerThread));
        printf("  cudaMemcpyAsync(H2D, pinned src) into GPU-node half: %s, data %s\n", c2 ? "ok" : "FAIL",
               c2 && memcmp(p, pinned, 64 << 20) == 0 ? "MATCH" : "MISMATCH");
        cudaFreeHost(pinned);
    }
    bool c3 = RT(cudaMemsetAsync(p + half - 4096, 0, 8192, cudaStreamPerThread)) && RT(cudaStreamSynchronize(cudaStreamPerThread));
    printf("  cudaMemsetAsync across the GPU/CPU boundary: %s, data %s\n", c3 ? "ok" : "FAIL",
           c3 && p[half - 1] == 0 && p[half] == 0 ? "MATCH" : "MISMATCH");
    print_hist("after copies, GPU half:", node_hist(p, half, pg));
    print_hist("after copies, CPU half:", node_hist(p + half, half, pg));
    ok = ok && c1 && c2 && c3;
    munmap(p, total);
    printf("  RESULT numa: %s\n", ok ? "OK" : "FAIL");
    if (!ok) g_ok = false;
}

int main() {
    const int dev = getenv("PROBE_DEVICE") ? atoi(getenv("PROBE_DEVICE")) : 0;
    if (!RT(cudaSetDevice(dev)) || !RT(cudaFree(nullptr))) return 1;
    cuInit(0);
    CUdevice cd; DRV(cuDeviceGet(&cd, dev));
    char name[256] = {}; cuDeviceGetName(name, sizeof name, cd);
    int pma = -1, ats = -1, numa_id = -1, host_numa = -1;
    cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, dev);
    cudaDeviceGetAttribute(&ats, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);
#ifdef HAVE_NUMA_ID
    DRV(cuDeviceGetAttribute(&numa_id, CU_DEVICE_ATTRIBUTE_NUMA_ID, cd));
#endif
#ifdef HAVE_HOST_NUMA_ID
    DRV(cuDeviceGetAttribute(&host_numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd));
#endif
    int drv = 0, rtv = 0; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rtv);
    printf("device %d: %s  driver_api=%d runtime=%d\n", dev, name, drv, rtv);
    printf("  pageableMemoryAccess=%d usesHostPageTables(ATS)=%d gpuMemNumaId=%d hostNumaId=%d pagesize=%ld\n",
           pma, ats, numa_id, host_numa, sysconf(_SC_PAGESIZE));

    const int gpu_node = getenv("PROBE_GPU_NODE") ? atoi(getenv("PROBE_GPU_NODE")) : numa_id;
    const int cpu_node = getenv("PROBE_CPU_NODE") ? atoi(getenv("PROBE_CPU_NODE")) : host_numa;
    probe_egm(dev, host_numa);
    probe_numa(gpu_node, cpu_node);
    printf("\nPROBE OVERALL: %s\n", g_ok ? "OK" : "SOME FAILURES (see above)");
    return 0;
}
