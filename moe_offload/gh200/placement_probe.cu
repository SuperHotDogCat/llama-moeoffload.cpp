// Standalone probe: can this GH200 build a mixed HBM/CPU range that a GPU kernel reads in place?
// Tests the numa backend (mmap + mbind, read via ATS) and the egm backend (cuMem* with HOST_NUMA).
// Build: nvcc -O2 -o placement_probe placement_probe.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>

#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define RT(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { printf("  FAIL %s -> %s\n", #call, cudaGetErrorString(e_)); return false; } } while (0)
#define DRV(call) do { CUresult e_ = (call); if (e_ != CUDA_SUCCESS) { const char * s_ = nullptr; cuGetErrorString(e_, &s_); printf("  FAIL %s -> %s\n", #call, s_ ? s_ : "?"); return false; } } while (0)

static const unsigned long long PATTERN = 0x0101010101010101ULL;

__global__ void k_sum(const unsigned long long * p, size_t n, unsigned long long * out) {
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        s += p[i];
    }
    atomicAdd(out, s);
}

static long sys_mbind(void * addr, size_t len, int node) {
    unsigned long mask[16] = {0};
    mask[node / 64] |= 1UL << (node % 64);
    return syscall(SYS_mbind, addr, len, MPOL_BIND, mask, sizeof(mask) * 8, MPOL_MF_STRICT | MPOL_MF_MOVE);
}

// node of each page, or negative errno
static std::vector<int> page_nodes(void * addr, size_t len, size_t pg) {
    size_t n = len / pg;
    std::vector<void *> pages(n);
    std::vector<int> status(n, -999);
    for (size_t i = 0; i < n; i++) pages[i] = (char *) addr + i * pg;
    if (syscall(SYS_move_pages, 0, n, pages.data(), nullptr, status.data(), 0) != 0) {
        printf("  move_pages failed: %s\n", strerror(errno));
    }
    return status;
}

static long node_mem_kb(int node) {
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        auto p = line.find("MemTotal:");
        if (p != std::string::npos) return atol(line.c_str() + p + 9);
    }
    return -1;
}

static bool gpu_sum(const void * p, size_t bytes, unsigned long long & got, float * ms = nullptr, int iters = 1) {
    unsigned long long * d_out;
    RT(cudaMalloc(&d_out, sizeof(*d_out)));
    int sms = 0;
    RT(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaEvent_t a, b;
    RT(cudaEventCreate(&a));
    RT(cudaEventCreate(&b));
    for (int it = 0; it < iters; it++) {
        RT(cudaMemset(d_out, 0, sizeof(*d_out)));
        if (it == iters - 1) RT(cudaEventRecord(a));
        k_sum<<<sms * 8, 256>>>((const unsigned long long *) p, bytes / 8, d_out);
        if (it == iters - 1) RT(cudaEventRecord(b));
        RT(cudaGetLastError());
    }
    RT(cudaDeviceSynchronize());
    RT(cudaMemcpy(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost));
    if (ms) RT(cudaEventElapsedTime(ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(d_out);
    return true;
}

static bool probe_numa(int dev, int gpu_node, int cpu_node, size_t pg) {
    printf("\n[numa] dev %d: gpu_node=%d (MemTotal %ld kB) cpu_node=%d page=%zu\n", dev, gpu_node, gpu_node >= 0 ? node_mem_kb(gpu_node) : -1, cpu_node, pg);
    const bool gpu_node_ok = gpu_node >= 0 && node_mem_kb(gpu_node) > 0;
    if (!gpu_node_ok) {
        printf("  GPU NUMA node has no memory (CDMM mode or unknown): numa backend NOT viable for GPU-side pages\n");
    }
    const size_t n_pages = 8;
    const size_t len = n_pages * pg;
    void * p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { printf("  FAIL mmap: %s\n", strerror(errno)); return false; }
    // first half GPU node, second half CPU node
    if (gpu_node_ok && sys_mbind(p, len / 2, gpu_node) != 0) printf("  mbind(gpu_node=%d) failed: %s\n", gpu_node, strerror(errno));
    if (sys_mbind((char *) p + (gpu_node_ok ? len / 2 : 0), gpu_node_ok ? len / 2 : len, cpu_node) != 0) printf("  mbind(cpu_node=%d) failed: %s\n", cpu_node, strerror(errno));
    memset(p, 1, len); // first touch from the CPU
    auto st = page_nodes(p, len, pg);
    printf("  page nodes after CPU first touch:");
    for (int s : st) printf(" %d", s);
    printf("\n");
    unsigned long long got = 0;
    bool ok = gpu_sum(p, len, got, nullptr, 50);
    unsigned long long want = PATTERN * (len / 8);
    printf("  GPU in-place read: %s (got %llx want %llx)\n", ok && got == want ? "PASS" : "FAIL", got, want);
    st = page_nodes(p, len, pg);
    printf("  page nodes after 50 GPU reads (migration check):");
    for (int s : st) printf(" %d", s);
    printf("\n");
    munmap(p, len);

    // bandwidth: 1 GiB on each node read in place by the GPU
    const size_t big = 1ull << 30;
    for (int node : {gpu_node_ok ? gpu_node : -1, cpu_node}) {
        if (node < 0) continue;
        void * q = mmap(nullptr, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (q == MAP_FAILED) { printf("  FAIL mmap 1 GiB\n"); continue; }
        if (sys_mbind(q, big, node) != 0) { printf("  mbind 1 GiB node %d failed: %s\n", node, strerror(errno)); munmap(q, big); continue; }
        memset(q, 1, big);
        float ms = 0;
        if (gpu_sum(q, big, got, &ms, 5)) printf("  GPU read of 1 GiB on node %d (mbind): %.1f GB/s\n", node, big / ms / 1e6);
        munmap(q, big);
    }
    void * h;
    if (cudaMalloc(&h, big) == cudaSuccess) {
        cudaMemset(h, 1, big);
        float ms = 0;
        if (gpu_sum(h, big, got, &ms, 5)) printf("  GPU read of 1 GiB cudaMalloc (HBM): %.1f GB/s\n", big / ms / 1e6);
        cudaFree(h);
    }
    return true;
}

static bool probe_egm(int dev, int host_numa) {
    printf("\n[egm] dev %d: host_numa=%d\n", dev, host_numa);
    if (host_numa < 0) { printf("  no host NUMA id: egm NOT viable\n"); return false; }
    CUmemAllocationProp gp = {}, cp = {};
    gp.type = CU_MEM_ALLOCATION_TYPE_PINNED; gp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;    gp.location.id = dev;
    cp.type = CU_MEM_ALLOCATION_TYPE_PINNED; cp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; cp.location.id = host_numa;
    size_t g1 = 0, g2 = 0, r1 = 0, r2 = 0;
    DRV(cuMemGetAllocationGranularity(&g1, &gp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    DRV(cuMemGetAllocationGranularity(&g2, &cp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    DRV(cuMemGetAllocationGranularity(&r1, &gp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    DRV(cuMemGetAllocationGranularity(&r2, &cp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    printf("  granularity min device=%zu host_numa=%zu, recommended device=%zu host_numa=%zu\n", g1, g2, r1, r2);
    const size_t gran = g1 > g2 ? g1 : g2;
    CUdeviceptr base;
    DRV(cuMemAddressReserve(&base, 2 * gran, gran, 0, 0));
    CUmemGenericAllocationHandle h0, h1;
    DRV(cuMemCreate(&h0, gran, &gp, 0));
    DRV(cuMemCreate(&h1, gran, &cp, 0));
    DRV(cuMemMap(base, gran, 0, h0, 0));
    DRV(cuMemMap(base + gran, gran, 0, h1, 0));
    DRV(cuMemRelease(h0));
    DRV(cuMemRelease(h1));
    CUmemAccessDesc acc = {};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; acc.location.id = dev; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DRV(cuMemSetAccess(base, 2 * gran, &acc, 1));
    std::vector<unsigned char> src(2 * gran, 1);
    RT(cudaMemcpy((void *) base, src.data(), src.size(), cudaMemcpyHostToDevice));
    unsigned long long got = 0;
    bool ok = gpu_sum((void *) base, 2 * gran, got);
    unsigned long long want = PATTERN * (2 * gran / 8);
    printf("  GPU read of mixed DEVICE+HOST_NUMA range: %s\n", ok && got == want ? "PASS" : "FAIL");
    for (int i = 0; i < 2; i++) {
        CUmemGenericAllocationHandle h;
        CUmemAllocationProp prop = {};
        DRV(cuMemRetainAllocationHandle(&h, (void *) (base + i * gran)));
        DRV(cuMemGetAllocationPropertiesFromHandle(&prop, h));
        DRV(cuMemRelease(h));
        printf("  chunk %d location type=%d id=%d\n", i, (int) prop.location.type, prop.location.id);
    }
    DRV(cuMemUnmap(base, 2 * gran));
    DRV(cuMemAddressFree(base, 2 * gran));
    return true;
}

// do pages bound to the GPU node stay there when cudaMalloc later needs HBM? (driver reclaim / compaction)
static bool probe_reclaim(int gpu_node, size_t pg, double fill_gib) {
    printf("\n[reclaim] pages mbind'ed to node %d, then cudaMalloc until %.0f GiB of HBM stays free\n", gpu_node, fill_gib);
    const size_t len = 16ull << 30, hole = 1ull << 20;
    char * p = (char *) mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { printf("  FAIL mmap: %s\n", strerror(errno)); return false; }
    if (sys_mbind(p, len, gpu_node) != 0) { printf("  FAIL mbind: %s\n", strerror(errno)); munmap(p, len); return false; }
    memset(p, 1, len);
    // free every other 1 MiB: fragments node memory the way freed buffers of other allocations do
    for (size_t off = 0; off < len; off += 2 * hole) madvise(p + off, hole, MADV_DONTNEED);
    auto count = [&](const char * when) {
        size_t on = 0, other = 0, absent = 0;
        for (size_t off = hole; off < len; off += 2 * hole) {
            for (int s : page_nodes(p + off, hole, pg)) (s == gpu_node ? on : s >= 0 ? other : absent)++;
        }
        printf("  %s: kept pages %.1f MiB on node %d, %.1f MiB on other nodes, %.1f MiB absent\n", when,
               on * pg / 1048576.0, gpu_node, other * pg / 1048576.0, absent * pg / 1048576.0);
    };
    count("before cudaMalloc");
    std::vector<void *> bufs;
    size_t fr = 0, tot = 0;
    const size_t chunk = 512ull << 20;
    while (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > (size_t) (fill_gib * (1ull << 30)) + chunk) {
        void * b = nullptr;
        if (cudaMalloc(&b, chunk) != cudaSuccess) { cudaGetLastError(); break; }
        bufs.push_back(b);
    }
    cudaMemGetInfo(&fr, &tot);
    printf("  allocated %.1f GiB with cudaMalloc, %.1f GiB free\n", bufs.size() * chunk / 1073741824.0, fr / 1073741824.0);
    count("after cudaMalloc");
    for (void * b : bufs) cudaFree(b);
    munmap(p, len);
    return true;
}

// GPU read bandwidth of HOST_NUMA (egm) memory: one handle, and 2 MiB handles (as the egm backend maps many ranges)
static bool probe_egm_bw(int dev, int host_numa) {
    printf("\n[egm bandwidth] dev %d host_numa %d\n", dev, host_numa);
    const size_t big = 1ull << 30;
    for (int loc : { (int) CU_MEM_LOCATION_TYPE_DEVICE, (int) CU_MEM_LOCATION_TYPE_HOST_NUMA }) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = (CUmemLocationType) loc;
        prop.location.id = loc == CU_MEM_LOCATION_TYPE_DEVICE ? dev : host_numa;
        size_t gran = 0;
        DRV(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        for (size_t piece : { big, gran }) {
            CUdeviceptr base;
            DRV(cuMemAddressReserve(&base, big, gran, 0, 0));
            for (size_t off = 0; off < big; off += piece) {
                CUmemGenericAllocationHandle h;
                DRV(cuMemCreate(&h, piece, &prop, 0));
                DRV(cuMemMap(base + off, piece, 0, h, 0));
                DRV(cuMemRelease(h));
            }
            CUmemAccessDesc acc = {};
            acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; acc.location.id = dev; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            DRV(cuMemSetAccess(base, big, &acc, 1));
            RT(cudaMemset((void *) base, 1, big));
            unsigned long long got = 0;
            float ms = 0;
            if (gpu_sum((void *) base, big, got, &ms, 5)) {
                printf("  GPU read of 1 GiB %s in %zu MiB handles: %.1f GB/s\n",
                       loc == CU_MEM_LOCATION_TYPE_DEVICE ? "DEVICE" : "HOST_NUMA", piece >> 20, big / ms / 1e6);
            }
            DRV(cuMemUnmap(base, big));
            DRV(cuMemAddressFree(base, big));
        }
    }
    return true;
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { puts("no CUDA devices"); return 0; }
    cuInit(0);
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    printf("CUDA_VERSION (headers) %d, devices %d, page %zu\n", CUDA_VERSION, n, pg);
    for (int d = 0; d < n; d++) {
        cudaSetDevice(d);
        cudaFree(0);
        CUdevice cd;
        cuDeviceGet(&cd, d);
        int pma = -1, ats = -1, numa_cfg = -1, numa_id = -1, host_numa = -1;
        cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, d);
        cudaDeviceGetAttribute(&ats, cudaDevAttrPageableMemoryAccessUsesHostPageTables, d);
#if CUDA_VERSION >= 12020
        cuDeviceGetAttribute(&numa_cfg, CU_DEVICE_ATTRIBUTE_NUMA_CONFIG, cd);
        cuDeviceGetAttribute(&numa_id, CU_DEVICE_ATTRIBUTE_NUMA_ID, cd);
        cuDeviceGetAttribute(&host_numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
#endif
        printf("\n==== dev %d: pageableMemoryAccess=%d usesHostPageTables=%d NUMA_CONFIG=%d (1 = HBM is a NUMA node) NUMA_ID=%d HOST_NUMA_ID=%d\n",
               d, pma, ats, numa_cfg, numa_id, host_numa);
        if (!probe_numa(d, numa_cfg == 1 ? numa_id : -1, host_numa >= 0 ? host_numa : 0, pg)) printf("  numa probe aborted\n");
        if (!probe_egm(d, host_numa)) printf("  egm probe aborted\n");
        if (getenv("PROBE_EXTRA")) {
            if (host_numa >= 0 && !probe_egm_bw(d, host_numa)) printf("  egm bandwidth probe aborted\n");
            if (numa_cfg == 1 && numa_id >= 0 && !probe_reclaim(numa_id, pg, 4.0)) printf("  reclaim probe aborted\n");
        }
    }
    return 0;
}
