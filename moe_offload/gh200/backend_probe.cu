// Phase-1 probe: can this machine build mixed-placement ranges with each backend?
// Build: nvcc -O2 -o backend_probe backend_probe.cu -lcuda   (optionally -DHAVE_NUMAIF -lnuma)
// Prints one "PROBE <name>: OK|FAIL ..." line per test. Never aborts on a failed test.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <cuda.h>
#include <cuda_runtime.h>

#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_MF_STRICT
#define MPOL_MF_STRICT (1 << 0)
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE (1 << 1)
#endif

static long sys_mbind(void *addr, unsigned long len, int mode, const unsigned long *mask, unsigned long maxnode, unsigned flags) {
    return syscall(SYS_mbind, addr, len, mode, mask, maxnode, flags);
}
static long sys_move_pages(int pid, unsigned long count, void **pages, const int *nodes, int *status, int flags) {
    return syscall(SYS_move_pages, pid, count, pages, nodes, status, flags);
}

__global__ void sum_kernel(const uint32_t *p, size_t n, unsigned long long *out) {
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) s += p[i];
    atomicAdd(out, s);
}

static unsigned long long gpu_sum(const void *p, size_t bytes) {
    unsigned long long *d = nullptr, h = 0;
    cudaMalloc(&d, sizeof(*d));
    cudaMemset(d, 0, sizeof(*d));
    sum_kernel<<<256, 256>>>((const uint32_t *)p, bytes / 4, d);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("    kernel error: %s\n", cudaGetErrorString(e)); cudaGetLastError(); cudaFree(d); return ~0ULL; }
    cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(d);
    return h;
}
static unsigned long long expect_sum(size_t bytes) {
    unsigned long long s = 0;
    for (size_t i = 0; i < bytes / 4; i++) s += (uint32_t)(i * 2654435761u);
    return s;
}
static void fill(uint32_t *h, size_t bytes) { for (size_t i = 0; i < bytes / 4; i++) h[i] = (uint32_t)(i * 2654435761u); }

int main() {
    int dev = 0;
    if (cudaSetDevice(dev) != cudaSuccess) { puts("PROBE cuda: FAIL no device"); return 0; }
    cuInit(0);
    CUdevice cd; cuDeviceGet(&cd, dev);
    int numa = -1;
#if CUDA_VERSION >= 12020
    cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cd);
    {
        int numa_cfg = -1, mem_numa = -1;
        CUresult ra = cuDeviceGetAttribute(&numa_cfg, CU_DEVICE_ATTRIBUTE_NUMA_CONFIG, cd);
        CUresult rb = cuDeviceGetAttribute(&mem_numa, CU_DEVICE_ATTRIBUTE_NUMA_ID, cd);
        printf("INFO numaConfig=%d (r=%d) gpuMemNumaId=%d (r=%d)\n", numa_cfg, ra, mem_numa, rb);
    }
#endif
    int pma = 0, ats = 0, vmm = 0;
    cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, dev);
    cudaDeviceGetAttribute(&ats, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);
    cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd);
    long pg = sysconf(_SC_PAGESIZE);
    printf("INFO dev=%d hostNumaId=%d pageable=%d ats=%d vmm=%d pagesize=%ld CUDA_VERSION=%d\n", dev, numa, pma, ats, vmm, pg, CUDA_VERSION);

    // ---------------- EGM (VMM + HOST_NUMA) ----------------
#if CUDA_VERSION >= 12020
    {
        CUmemAllocationProp gp = {}, hp = {};
        gp.type = CU_MEM_ALLOCATION_TYPE_PINNED; gp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;    gp.location.id = dev;
        hp.type = CU_MEM_ALLOCATION_TYPE_PINNED; hp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; hp.location.id = numa;
        size_t g1 = 0, g2 = 0, g1m = 0, g2m = 0;
        CUresult r1 = cuMemGetAllocationGranularity(&g1, &gp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
        CUresult r2 = cuMemGetAllocationGranularity(&g2, &hp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
        cuMemGetAllocationGranularity(&g1m, &gp, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        cuMemGetAllocationGranularity(&g2m, &hp, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        printf("INFO egm granularity: device rec=%zu min=%zu (r=%d)  host_numa rec=%zu min=%zu (r=%d)\n", g1, g1m, r1, g2, g2m, r2);
        size_t gran = g1m > g2m ? g1m : g2m;
        if (r2 != CUDA_SUCCESS || gran == 0) {
            printf("PROBE egm: FAIL granularity query r=%d\n", r2);
        } else {
            // 4 chunks: GPU, CPU, GPU, CPU
            size_t total = 4 * gran;
            CUdeviceptr base = 0;
            CUresult r = cuMemAddressReserve(&base, total, gran, 0, 0);
            bool ok = r == CUDA_SUCCESS;
            for (int i = 0; ok && i < 4; i++) {
                CUmemGenericAllocationHandle h;
                r = cuMemCreate(&h, gran, (i % 2 == 0) ? &gp : &hp, 0);
                if (r != CUDA_SUCCESS) { const char *s; cuGetErrorName(r, &s); printf("    cuMemCreate(%s) -> %s\n", i%2?"HOST_NUMA":"DEVICE", s); ok = false; break; }
                r = cuMemMap(base + i * gran, gran, 0, h, 0);
                if (r != CUDA_SUCCESS) { printf("    cuMemMap -> %d\n", r); ok = false; }
                cuMemRelease(h);
            }
            CUmemAccessDesc acc[2] = {};
            acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;    acc[0].location.id = dev; acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; acc[1].location.id = numa; acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (ok) {
                r = cuMemSetAccess(base, total, acc, 1);
                if (r != CUDA_SUCCESS) { printf("    cuMemSetAccess(dev) -> %d\n", r); ok = false; }
            }
            if (ok) {
                // host access to whole range (both kinds) - only needed for CPU-side loads; optional
                CUresult rh = cuMemSetAccess(base, total, acc, 2);
                printf("INFO egm cuMemSetAccess(dev+host_numa) -> %d (0 = CPU can also access)\n", rh);
                std::vector<uint32_t> h(total / 4); fill(h.data(), total);
                cudaError_t ce = cudaMemcpy((void *)base, h.data(), total, cudaMemcpyHostToDevice);
                unsigned long long s = gpu_sum((void *)base, total);
                printf("PROBE egm: %s (memcpy=%s sum=%llu expect=%llu)\n", (ce == cudaSuccess && s == expect_sum(total)) ? "OK" : "FAIL",
                       cudaGetErrorString(ce), s, expect_sum(total));
                // memcpy into a sub-range spanning a GPU/CPU chunk boundary at an unaligned offset
                ce = cudaMemcpy((char *)base + gran - 4096, h.data(), 8192, cudaMemcpyHostToDevice);
                printf("PROBE egm_memcpy_cross_boundary: %s\n", ce == cudaSuccess ? "OK" : cudaGetErrorString(ce));
                cudaGetLastError();
            } else {
                printf("PROBE egm: FAIL setup\n");
            }
            if (base) { cuMemUnmap(base, total); cuMemAddressFree(base, total); }
        }
    }
#else
    puts("PROBE egm: FAIL CU_MEM_LOCATION_TYPE_HOST_NUMA not in headers");
#endif

    // ---------------- NUMA (mmap + mbind) ----------------
    {
        int cpu_node = numa >= 0 ? numa : 0;
        int gpu_node = -1;
        // HBM NUMA node: a node with memory and no CPUs (first one found other than cpu_node)
        for (int n = 0; n < 64; n++) {
            char path[256]; snprintf(path, sizeof path, "/sys/devices/system/node/node%d/cpulist", n);
            FILE *f = fopen(path, "r"); if (!f) continue;
            char buf[256] = {0}; if (!fgets(buf, sizeof buf, f)) buf[0] = 0; fclose(f);
            snprintf(path, sizeof path, "/sys/devices/system/node/node%d/meminfo", n);
            FILE *m = fopen(path, "r"); long kb = 0;
            if (m) { char line[256]; while (fgets(line, sizeof line, m)) { if (strstr(line, "MemTotal")) { char *p = strstr(line, ":"); kb = atol(p + 1); } } fclose(m); }
            bool nocpu = (buf[0] == '\n' || buf[0] == 0);
            printf("INFO node%d cpus=[%s] MemTotal=%ld kB%s\n", n, strtok(buf, "\n") ? buf : "", kb, nocpu && kb > 0 ? "  <- CPU-less memory node" : "");
            if (nocpu && kb > 0 && gpu_node < 0 && n != cpu_node) gpu_node = n;
        }
        printf("INFO numa cpu_node=%d gpu_node(guess, first CPU-less node w/ memory)=%d\n", cpu_node, gpu_node);
        size_t total = 8 * (size_t)pg;
        void *p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        bool ok = p != MAP_FAILED;
        unsigned long cmask = 1UL << cpu_node, gmask = gpu_node >= 0 ? (1UL << gpu_node) : 0;
        if (ok && sys_mbind(p, 4 * pg, MPOL_BIND, &cmask, 64, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) { perror("    mbind cpu"); ok = false; }
        bool gpu_ok = false;
        if (ok && gpu_node >= 0) {
            if (sys_mbind((char *)p + 4 * pg, 4 * pg, MPOL_BIND, &gmask, 64, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) perror("    mbind gpu");
            else gpu_ok = true;
        }
        // unaligned mbind must be EINVAL (documents the alignment requirement)
        if (ok) { long rr = sys_mbind((char *)p + 4096 + 1, pg, MPOL_BIND, &cmask, 64, 0); printf("INFO mbind unaligned addr -> %ld (expect -1/EINVAL)\n", rr); }
        if (ok) {
            fill((uint32_t *)p, total);  // CPU first-touch under the policy
            void *pages[8]; int status[8];
            for (int i = 0; i < 8; i++) pages[i] = (char *)p + i * pg;
            sys_move_pages(0, 8, pages, nullptr, status, 0);
            printf("INFO numa page nodes after CPU touch:"); for (int i = 0; i < 8; i++) printf(" %d", status[i]); printf("\n");
            unsigned long long s = gpu_sum(p, total);
            printf("PROBE numa_gpu_read: %s (sum=%llu expect=%llu)\n", s == expect_sum(total) ? "OK" : "FAIL", s, expect_sum(total));
            // read many times to give access-counter migration a chance
            for (int it = 0; it < 200; it++) gpu_sum(p, total);
            sys_move_pages(0, 8, pages, nullptr, status, 0);
            printf("INFO numa page nodes after 200 GPU reads:"); for (int i = 0; i < 8; i++) printf(" %d", status[i]); printf("\n");
            // cudaMemcpy H2D into pageable (ATS) memory
            std::vector<uint32_t> h(total / 4); fill(h.data(), total);
            cudaError_t ce = cudaMemcpy(p, h.data(), total, cudaMemcpyHostToDevice);
            printf("PROBE numa_cudaMemcpy_H2D_into_range: %s\n", ce == cudaSuccess ? "OK" : cudaGetErrorString(ce));
            cudaGetLastError();
            cudaPointerAttributes pa; ce = cudaPointerGetAttributes(&pa, p);
            printf("INFO cudaPointerGetAttributes(numa ptr): err=%s type=%d\n", cudaGetErrorString(ce), (int)pa.type);
            cudaGetLastError();
            printf("PROBE numa_gpu_node_mbind: %s\n", gpu_ok ? "OK" : "FAIL");
        } else {
            puts("PROBE numa: FAIL setup");
        }
        if (p != MAP_FAILED) munmap(p, total);
    }

    // ---------------- UVM ----------------
    {
        size_t total = 8 << 20;
        void *p = nullptr;
        cudaError_t ce = cudaMallocManaged(&p, total);
        printf("PROBE uvm_alloc: %s\n", ce == cudaSuccess ? "OK" : cudaGetErrorString(ce));
        if (ce == cudaSuccess) cudaFree(p);
    }
    return 0;
}
