// Standalone GH200 placement probe: device attributes, egm (VMM + HOST_NUMA), numa (mmap + mbind over ATS),
// cudaMemcpy into mbind memory, and GPU read bandwidth per placement.
// build: nvcc -O2 -o probe_placement probe_placement.cu -lcuda
// usage: ./probe_placement [device] [gpu_numa_node_override] [cpu_numa_node_override]
#include <cuda.h>
#include <cuda_runtime.h>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("  CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); } } while (0)
#define CKD(x) ([&]() { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char * s_ = nullptr; cuGetErrorString(r_, &s_); printf("  CU error %s at %s:%d: %d %s\n", #x, __FILE__, __LINE__, (int) r_, s_ ? s_ : "?"); } return r_; }())

static long sys_mbind(void * addr, unsigned long len, int mode, const unsigned long * mask, unsigned long maxnode, unsigned flags) {
    return syscall(SYS_mbind, addr, len, mode, mask, maxnode, flags);
}
static long sys_move_pages(int pid, unsigned long count, void ** pages, const int * nodes, int * status, int flags) {
    return syscall(SYS_move_pages, pid, count, pages, nodes, status, flags);
}

__global__ void k_fill(uint32_t * p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        p[i] = (uint32_t) i * 2654435761u + seed;
    }
}
__global__ void k_sum(const uint4 * p, size_t n, unsigned long long * out) {
    unsigned long long s = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint4 v = p[i];
        s += (unsigned long long) v.x + v.y + v.z + v.w;
    }
    atomicAdd(out, s);
}

static unsigned long long host_sum(const uint32_t * p, size_t n) {
    unsigned long long s = 0;
    for (size_t i = 0; i < n; i++) s += p[i];
    return s;
}

// returns GB/s of a GPU read of [p, p+bytes), checks the sum against expect when expect != 0
static double gpu_read_bw(const void * p, size_t bytes, unsigned long long expect, const char * what) {
    unsigned long long * d_out = nullptr;
    CK(cudaMalloc(&d_out, sizeof(*d_out)));
    const size_t n = bytes / sizeof(uint4);
    double best = 0;
    unsigned long long got = 0;
    for (int it = 0; it < 4; it++) {
        CK(cudaMemset(d_out, 0, sizeof(*d_out)));
        CK(cudaDeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        k_sum<<<264 * 4, 512>>>((const uint4 *) p, n, d_out);
        CK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        if (it > 0 && bytes / s / 1e9 > best) best = bytes / s / 1e9;
        CK(cudaMemcpy(&got, d_out, sizeof(got), cudaMemcpyDeviceToHost));
    }
    CK(cudaGetLastError());
    printf("  %-34s read %.0f MiB: %8.1f GB/s  sum %s\n", what, bytes / 1048576.0, best,
           expect == 0 ? "(not checked)" : (got == expect ? "OK" : "MISMATCH"));
    cudaFree(d_out);
    return best;
}

int main(int argc, char ** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    CK(cudaFree(0));
    CUdevice cdev;
    CKD(cuDeviceGet(&cdev, dev));

    int pma = -1, ats = -1, host_numa = -1, numa_cfg = -1, numa_id = -1, vmm = -1;
    cudaDeviceGetAttribute(&pma, cudaDevAttrPageableMemoryAccess, dev);
    cudaDeviceGetAttribute(&ats, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);
    cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cdev);
#if CUDA_VERSION >= 12020
    cuDeviceGetAttribute(&host_numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cdev);
    cuDeviceGetAttribute(&numa_cfg, CU_DEVICE_ATTRIBUTE_NUMA_CONFIG, cdev);
    cuDeviceGetAttribute(&numa_id, CU_DEVICE_ATTRIBUTE_NUMA_ID, cdev);
#endif
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    printf("== attributes (device %d, CUDA_VERSION %d)\n", dev, CUDA_VERSION);
    printf("  pageableMemoryAccess=%d usesHostPageTables=%d vmm=%d hostNumaId=%d numaConfig=%d numaId(GPU mem node)=%d pagesize=%zu\n",
           pma, ats, vmm, host_numa, numa_cfg, numa_id, pg);
    if (argc > 2) {
        numa_id = atoi(argv[2]);
        printf("  GPU NUMA node overridden to %d\n", numa_id);
    }
    if (host_numa < 0) {
        // hostNumaId is -1 when EGM is not enabled; try HOST_NUMA allocations on the CPU node anyway
        host_numa = argc > 3 ? atoi(argv[3]) : 0;
        printf("  hostNumaId < 0 (EGM not enabled?): using CPU node %d for HOST_NUMA and numa tests\n", host_numa);
    }

    const size_t bw_bytes = (size_t) 1 << 30;
    const size_t n32 = bw_bytes / 4;
    std::vector<uint32_t> ref(n32);
    for (size_t i = 0; i < n32; i++) ref[i] = (uint32_t) i * 2654435761u + 7;
    const unsigned long long ref_sum = host_sum(ref.data(), n32);

    printf("== baseline cudaMalloc (HBM)\n");
    {
        void * d = nullptr;
        CK(cudaMalloc(&d, bw_bytes));
        CK(cudaMemcpy(d, ref.data(), bw_bytes, cudaMemcpyHostToDevice));
        gpu_read_bw(d, bw_bytes, ref_sum, "cudaMalloc");
        cudaFree(d);
    }

    printf("== egm: VMM with DEVICE + HOST_NUMA chunks\n");
#if CUDA_VERSION >= 12020
    {
        CUmemAllocationProp gp = {}, cp = {};
        gp.type = CU_MEM_ALLOCATION_TYPE_PINNED; gp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;    gp.location.id = dev;
        cp.type = CU_MEM_ALLOCATION_TYPE_PINNED; cp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; cp.location.id = host_numa;
        size_t g_min = 0, g_rec = 0, c_min = 0, c_rec = 0;
        CKD(cuMemGetAllocationGranularity(&g_min, &gp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        CKD(cuMemGetAllocationGranularity(&g_rec, &gp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        CKD(cuMemGetAllocationGranularity(&c_min, &cp, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        CKD(cuMemGetAllocationGranularity(&c_rec, &cp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        printf("  granularity DEVICE min=%zu rec=%zu  HOST_NUMA min=%zu rec=%zu\n", g_min, g_rec, c_min, c_rec);
        size_t gran = g_min > c_min ? g_min : c_min;
        if (gran == 0) gran = 2u << 20;
        const size_t half = (bw_bytes / 2 + gran - 1) / gran * gran;
        CUdeviceptr base = 0;
        CUmemGenericAllocationHandle hg = 0, hc = 0;
        bool ok = CKD(cuMemAddressReserve(&base, 2 * half, gran, 0, 0)) == CUDA_SUCCESS;
        ok = ok && CKD(cuMemCreate(&hg, half, &gp, 0)) == CUDA_SUCCESS;
        ok = ok && CKD(cuMemCreate(&hc, half, &cp, 0)) == CUDA_SUCCESS;
        ok = ok && CKD(cuMemMap(base, half, 0, hg, 0)) == CUDA_SUCCESS;
        ok = ok && CKD(cuMemMap(base + half, half, 0, hc, 0)) == CUDA_SUCCESS;
        if (ok) {
            CUmemAccessDesc acc = {};
            acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; acc.location.id = dev; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            ok = CKD(cuMemSetAccess(base, 2 * half, &acc, 1)) == CUDA_SUCCESS;
        }
        if (ok) {
            for (int i = 0; i < 2; i++) {
                CUmemGenericAllocationHandle h; CUmemAllocationProp q = {};
                if (CKD(cuMemRetainAllocationHandle(&h, (void *) (base + i * half))) == CUDA_SUCCESS) {
                    CKD(cuMemGetAllocationPropertiesFromHandle(&q, h));
                    printf("  chunk %d location.type=%d (1=DEVICE, %d=HOST_NUMA) id=%d\n", i, (int) q.location.type, (int) CU_MEM_LOCATION_TYPE_HOST_NUMA, q.location.id);
                    cuMemRelease(h);
                }
            }
            CK(cudaMemcpy((void *) base, ref.data(), 2 * half < bw_bytes ? 2 * half : bw_bytes, cudaMemcpyHostToDevice));
            printf("  egm H2D cudaMemcpy over both chunks: done\n");
            const size_t n_half = half / 4;
            gpu_read_bw((void *) base,          half, host_sum(ref.data(), n_half), "egm DEVICE chunk");
            gpu_read_bw((void *) (base + half), half, host_sum(ref.data() + n_half, n_half), "egm HOST_NUMA chunk");
            printf("  EGM_OK=1\n");
        } else {
            printf("  EGM_OK=0\n");
        }
        if (base) { cuMemUnmap(base, 2 * half); cuMemAddressFree(base, 2 * half); }
        if (hg) cuMemRelease(hg);
        if (hc) cuMemRelease(hc);
    }
#else
    printf("  skipped: CUDA < 12.2\n  EGM_OK=0\n");
#endif

    printf("== numa: mmap + mbind (MPOL_BIND), CPU first touch, GPU reads via ATS\n");
    if (host_numa < 0 || numa_id < 0) {
        printf("  skipped: unknown host or GPU NUMA node (pass the GPU node as argv[2])\n  NUMA_OK=0\n");
    } else {
        // 2 halves + an odd split inside a page to test that page granularity works
        void * p = mmap(nullptr, bw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        const size_t half = bw_bytes / 2; // a multiple of every page size
        unsigned long mg = 1ul << numa_id, mc = 1ul << host_numa;
        long r1 = sys_mbind(p, half, 2 /*MPOL_BIND*/, &mg, 64, 1 /*MPOL_MF_STRICT*/);
        long r2 = sys_mbind((char *) p + half, half, 2, &mc, 64, 1);
        printf("  mbind gpu-half rc=%ld cpu-half rc=%ld errno=%d (%s)\n", r1, r2, errno, strerror(errno));
        long r3 = sys_mbind((char *) p + 1, pg, 2, &mg, 64, 1);
        printf("  mbind with unaligned addr rc=%ld (expect -1/EINVAL) errno=%d\n", r3, errno);
        memcpy(p, ref.data(), bw_bytes);
        const int npages = 8;
        void * pages[npages]; int status[npages];
        for (int i = 0; i < npages; i++) pages[i] = (char *) p + (size_t) i * (bw_bytes / npages);
        sys_move_pages(0, npages, pages, nullptr, status, 0);
        printf("  move_pages node per 1/8 of range (expect %d x4 then %d x4):", numa_id, host_numa);
        for (int i = 0; i < npages; i++) printf(" %d", status[i]);
        printf("\n");
        const size_t n_half = half / 4;
        gpu_read_bw(p,                  half, host_sum(ref.data(), n_half), "numa GPU-node half (ATS)");
        gpu_read_bw((char *) p + half,  half, host_sum(ref.data() + n_half, n_half), "numa CPU-node half (ATS, C2C)");
        sys_move_pages(0, npages, pages, nullptr, status, 0);
        printf("  move_pages after GPU reads:");
        for (int i = 0; i < npages; i++) printf(" %d", status[i]);
        printf("\n");
        // informational: does cudaMemcpy H2D work with an mbind destination?
        std::vector<uint32_t> src(1 << 20, 0xabcd1234u);
        cudaError_t e = cudaMemcpy((char *) p + half, src.data(), src.size() * 4, cudaMemcpyHostToDevice);
        bool same = e == cudaSuccess && memcmp((char *) p + half, src.data(), src.size() * 4) == 0;
        printf("  cudaMemcpy(H2D) into mbind memory: %s, data %s\n", cudaGetErrorString(e), same ? "OK" : "WRONG");
        (void) cudaGetLastError();
        printf("  NUMA_OK=%d\n", r1 == 0 && r2 == 0 && status[0] == numa_id && status[npages - 1] == host_numa);
        munmap(p, bw_bytes);
    }

    printf("== uvm: cudaMallocManaged pageable check\n");
    {
        void * m = nullptr;
        CK(cudaMallocManaged(&m, bw_bytes));
        memcpy(m, ref.data(), bw_bytes);
        gpu_read_bw(m, bw_bytes, ref_sum, "managed (no advice, 1st touch)");
        cudaFree(m);
    }
    return 0;
}
