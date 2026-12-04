#include "placed.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__linux__)
#define GGML_CUDA_PLACED_SUPPORTED
#endif

#ifdef GGML_CUDA_PLACED_SUPPORTED
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#if !defined(GGML_CUDA_NO_VMM) && CUDART_VERSION >= 12020
#define GGML_CUDA_PLACED_HAVE_EGM
#endif

static int placed_env_int(const char * name, int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

// NUMA node of the PCI device, -1 if unknown
static int placed_pci_numa_node(int device) {
    char bus_id[32] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    std::string id(bus_id);
    std::transform(id.begin(), id.end(), id.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    std::ifstream f("/sys/bus/pci/devices/" + id + "/numa_node");
    int node = -1;
    if (!(f >> node)) {
        return -1;
    }
    return node;
}

static long placed_mbind(void * addr, size_t len, int node) {
    std::vector<unsigned long> mask(node / (8 * sizeof(unsigned long)) + 1, 0);
    mask[node / (8 * sizeof(unsigned long))] = 1ul << (node % (8 * sizeof(unsigned long)));
    const int MPOL_BIND_      = 2;
    const int MPOL_MF_STRICT_ = 1;
    return syscall(SYS_mbind, addr, (unsigned long) len, MPOL_BIND_, mask.data(), (unsigned long) (mask.size() * 8 * sizeof(unsigned long)), MPOL_MF_STRICT_);
}

#ifdef GGML_CUDA_PLACED_HAVE_EGM
static CUmemAllocationProp placed_egm_prop(bool gpu, int device, int cpu_node) {
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = gpu ? CU_MEM_LOCATION_TYPE_DEVICE : CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id   = gpu ? device : cpu_node;
    return prop;
}

// maps one chunk of each kind and gives the device access, to check that EGM works
static bool placed_egm_probe(int device, int cpu_node, size_t * gran) {
    CUmemAllocationProp gp = placed_egm_prop(true,  device, cpu_node);
    CUmemAllocationProp cp = placed_egm_prop(false, device, cpu_node);
    size_t g1 = 0, g2 = 0;
    if (cuMemGetAllocationGranularity(&g1, &gp, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        cuMemGetAllocationGranularity(&g2, &cp, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
        return false;
    }
    *gran = std::max(g1, g2);

    CUdeviceptr base = 0;
    CUmemGenericAllocationHandle hg = 0, hc = 0;
    bool ok = cuMemAddressReserve(&base, 2 * *gran, *gran, 0, 0) == CUDA_SUCCESS;
    bool mg = false, mc = false;
    ok = ok && cuMemCreate(&hg, *gran, &gp, 0) == CUDA_SUCCESS;
    ok = ok && cuMemCreate(&hc, *gran, &cp, 0) == CUDA_SUCCESS;
    ok = ok && (mg = cuMemMap(base, *gran, 0, hg, 0) == CUDA_SUCCESS);
    ok = ok && (mc = cuMemMap(base + *gran, *gran, 0, hc, 0) == CUDA_SUCCESS);
    if (ok) {
        CUmemAccessDesc acc = {};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id   = device;
        acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ok = cuMemSetAccess(base, 2 * *gran, &acc, 1) == CUDA_SUCCESS;
    }
    if (mg) cuMemUnmap(base, *gran);
    if (mc) cuMemUnmap(base + *gran, *gran);
    if (hg) cuMemRelease(hg);
    if (hc) cuMemRelease(hc);
    if (base) cuMemAddressFree(base, 2 * *gran);
    (void) cudaGetLastError();
    return ok;
}
#endif // GGML_CUDA_PLACED_HAVE_EGM

bool ggml_cuda_placed_query(int device, ggml_cuda_placed_info * info) {
    static std::mutex mutex;
    static bool done[GGML_CUDA_MAX_DEVICES] = {};
    static ggml_cuda_placed_info cache[GGML_CUDA_MAX_DEVICES];

    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    std::lock_guard<std::mutex> lock(mutex);
    if (done[device]) {
        *info = cache[device];
        return true;
    }

    ggml_cuda_placed_info r = {};
    r.device        = device;
    r.page_size     = (size_t) sysconf(_SC_PAGESIZE);
    r.gpu_numa_node = -1;
    r.cpu_numa_node = -1;

    int pma = 0, ats = 0, managed = 0;
    cudaDeviceGetAttribute(&pma,     cudaDevAttrPageableMemoryAccess, device);
    cudaDeviceGetAttribute(&ats,     cudaDevAttrPageableMemoryAccessUsesHostPageTables, device);
    cudaDeviceGetAttribute(&managed, cudaDevAttrConcurrentManagedAccess, device);
#if CUDART_VERSION >= 12020
    int numa_config = 0, numa_id = -1, host_numa_id = -1;
    cudaDeviceGetAttribute(&numa_config,  cudaDevAttrNumaConfig, device);
    cudaDeviceGetAttribute(&numa_id,      cudaDevAttrNumaId, device);
    cudaDeviceGetAttribute(&host_numa_id, cudaDevAttrHostNumaId, device);
    if (numa_config == cudaDeviceNumaConfigNumaNode) {
        r.gpu_numa_node = numa_id;
    }
    r.cpu_numa_node = host_numa_id;
#endif
    (void) cudaGetLastError();
    if (r.cpu_numa_node < 0) {
        // the host NUMA id is only set with EGM; use the node of the PCI device instead
        r.cpu_numa_node = placed_pci_numa_node(device);
    }
    r.gpu_numa_node = placed_env_int("GGML_CUDA_PLACED_GPU_NODE", r.gpu_numa_node);
    r.cpu_numa_node = placed_env_int("GGML_CUDA_PLACED_CPU_NODE", r.cpu_numa_node);

    r.numa = pma == 1 && ats == 1 && r.gpu_numa_node >= 0 && r.cpu_numa_node >= 0 && r.gpu_numa_node != r.cpu_numa_node;
    r.uvm  = managed == 1;
#ifdef GGML_CUDA_PLACED_HAVE_EGM
    if (r.cpu_numa_node >= 0) {
        r.egm = placed_egm_probe(device, r.cpu_numa_node, &r.egm_gran);
    }
#endif

    cache[device] = r;
    done[device]  = true;
    *info = r;
    return true;
}

static bool placed_check_runs(size_t size, int n_runs, const size_t * run_begin, size_t gran) {
    if (n_runs < 1 || run_begin[0] != 0 || size == 0 || size % gran != 0) {
        return false;
    }
    for (int i = 0; i < n_runs; i++) {
        const size_t end = i + 1 < n_runs ? run_begin[i + 1] : size;
        if (run_begin[i] % gran != 0 || end <= run_begin[i] || end > size) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_placed_alloc(int device, ggml_cuda_placed_backend backend, size_t size, int n_runs, const size_t * run_begin, const bool * run_gpu,
        void ** ptr, bool * host_access, std::function<void()> * release) {
    ggml_cuda_placed_info info;
    ggml_cuda_placed_query(device, &info);

    switch (backend) {
        case GGML_CUDA_PLACED_EGM: {
#ifdef GGML_CUDA_PLACED_HAVE_EGM
            if (!info.egm) {
                GGML_LOG_ERROR("%s: EGM is not available on device %d\n", __func__, device);
                return false;
            }
            const size_t gran = info.egm_gran;
            if (!placed_check_runs(size, n_runs, run_begin, gran)) {
                GGML_LOG_ERROR("%s: runs are not aligned to the EGM granularity %zu\n", __func__, gran);
                return false;
            }
            CUdeviceptr base = 0;
            if (cuMemAddressReserve(&base, size, gran, 0, 0) != CUDA_SUCCESS) {
                GGML_LOG_ERROR("%s: cuMemAddressReserve of %zu bytes failed\n", __func__, size);
                return false;
            }
            int n_mapped = 0;
            bool ok = true;
            for (int i = 0; i < n_runs && ok; i++) {
                const size_t end = i + 1 < n_runs ? run_begin[i + 1] : size;
                const size_t len = end - run_begin[i];
                const CUmemAllocationProp prop = placed_egm_prop(run_gpu[i], device, info.cpu_numa_node);
                CUmemGenericAllocationHandle h = 0;
                CUresult res = cuMemCreate(&h, len, &prop, 0);
                if (res == CUDA_SUCCESS) {
                    res = cuMemMap(base + run_begin[i], len, 0, h, 0);
                    cuMemRelease(h);
                }
                if (res != CUDA_SUCCESS) {
                    const char * s = nullptr;
                    cuGetErrorString(res, &s);
                    GGML_LOG_ERROR("%s: EGM %s chunk of %zu bytes at offset %zu failed: %s\n", __func__, run_gpu[i] ? "device" : "host", len, run_begin[i], s ? s : "?");
                    ok = false;
                } else {
                    n_mapped = i + 1;
                }
            }
            if (ok) {
                CUmemAccessDesc acc = {};
                acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                acc.location.id   = device;
                acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                ok = cuMemSetAccess(base, size, &acc, 1) == CUDA_SUCCESS;
                if (!ok) {
                    GGML_LOG_ERROR("%s: cuMemSetAccess failed\n", __func__);
                }
            }
            if (!ok) {
                for (int i = 0; i < n_mapped; i++) {
                    const size_t end = i + 1 < n_runs ? run_begin[i + 1] : size;
                    cuMemUnmap(base + run_begin[i], end - run_begin[i]);
                }
                cuMemAddressFree(base, size);
                (void) cudaGetLastError();
                return false;
            }
            *ptr         = (void *) base;
            *host_access = false;
            *release     = [base, size]() {
                CU_CHECK(cuMemUnmap(base, size));
                CU_CHECK(cuMemAddressFree(base, size));
            };
            return true;
#else
            GGML_LOG_ERROR("%s: EGM support is not built (needs CUDA >= 12.2 and VMM)\n", __func__);
            return false;
#endif
        }
        case GGML_CUDA_PLACED_NUMA: {
            if (!info.numa) {
                GGML_LOG_ERROR("%s: NUMA placement is not available on device %d (needs ATS and a GPU NUMA node)\n", __func__, device);
                return false;
            }
            if (!placed_check_runs(size, n_runs, run_begin, info.page_size)) {
                GGML_LOG_ERROR("%s: runs are not aligned to the page size %zu\n", __func__, info.page_size);
                return false;
            }
            void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (p == MAP_FAILED) {
                GGML_LOG_ERROR("%s: mmap of %zu bytes failed: %s\n", __func__, size, strerror(errno));
                return false;
            }
            for (int i = 0; i < n_runs; i++) {
                const size_t end  = i + 1 < n_runs ? run_begin[i + 1] : size;
                const int    node = run_gpu[i] ? info.gpu_numa_node : info.cpu_numa_node;
                GGML_ASSERT(((uintptr_t) p + run_begin[i]) % info.page_size == 0 && (end - run_begin[i]) % info.page_size == 0);
                if (placed_mbind((char *) p + run_begin[i], end - run_begin[i], node) != 0) {
                    GGML_LOG_ERROR("%s: mbind of %zu bytes at offset %zu to node %d failed: %s\n", __func__, end - run_begin[i], run_begin[i], node, strerror(errno));
                    munmap(p, size);
                    return false;
                }
            }
            *ptr         = p;
            *host_access = true;
            *release     = [p, size]() { munmap(p, size); };
            return true;
        }
        case GGML_CUDA_PLACED_UVM: {
            if (!info.uvm) {
                GGML_LOG_ERROR("%s: managed memory is not available on device %d\n", __func__, device);
                return false;
            }
            if (!placed_check_runs(size, n_runs, run_begin, info.page_size)) {
                GGML_LOG_ERROR("%s: runs are not aligned to the page size %zu\n", __func__, info.page_size);
                return false;
            }
            void * p = nullptr;
            if (cudaMallocManaged(&p, size, cudaMemAttachGlobal) != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_ERROR("%s: cudaMallocManaged of %zu bytes failed\n", __func__, size);
                return false;
            }
            for (int i = 0; i < n_runs; i++) {
                const size_t end = i + 1 < n_runs ? run_begin[i + 1] : size;
                const size_t len = end - run_begin[i];
                char * q = (char *) p + run_begin[i];
#if CUDART_VERSION >= 12020
                cudaMemLocation gpu = {};
                gpu.type = cudaMemLocationTypeDevice;
                gpu.id   = device;
                cudaMemLocation cpu = {};
                cpu.type = info.cpu_numa_node >= 0 ? cudaMemLocationTypeHostNuma : cudaMemLocationTypeHost;
                cpu.id   = info.cpu_numa_node >= 0 ? info.cpu_numa_node : 0;
#if CUDART_VERSION >= 13000
                CUDA_CHECK(cudaMemAdvise(q, len, cudaMemAdviseSetPreferredLocation, run_gpu[i] ? gpu : cpu));
                CUDA_CHECK(cudaMemAdvise(q, len, cudaMemAdviseSetAccessedBy, gpu));
#else
                CUDA_CHECK(cudaMemAdvise_v2(q, len, cudaMemAdviseSetPreferredLocation, run_gpu[i] ? gpu : cpu));
                CUDA_CHECK(cudaMemAdvise_v2(q, len, cudaMemAdviseSetAccessedBy, gpu));
#endif
#else
                CUDA_CHECK(cudaMemAdvise(q, len, cudaMemAdviseSetPreferredLocation, run_gpu[i] ? device : cudaCpuDeviceId));
                CUDA_CHECK(cudaMemAdvise(q, len, cudaMemAdviseSetAccessedBy, device));
#endif
            }
            *ptr         = p;
            *host_access = true;
            *release     = [p]() { CUDA_CHECK(cudaFree(p)); };
            return true;
        }
    }
    GGML_LOG_ERROR("%s: unknown backend %d\n", __func__, (int) backend);
    return false;
}

#else // GGML_CUDA_PLACED_SUPPORTED

bool ggml_cuda_placed_query(int device, ggml_cuda_placed_info * info) {
    *info = {};
    info->device        = device;
    info->gpu_numa_node = -1;
    info->cpu_numa_node = -1;
    return true;
}

bool ggml_cuda_placed_alloc(int device, ggml_cuda_placed_backend backend, size_t size, int n_runs, const size_t * run_begin, const bool * run_gpu,
        void ** ptr, bool * host_access, std::function<void()> * release) {
    GGML_UNUSED(device); GGML_UNUSED(backend); GGML_UNUSED(size); GGML_UNUSED(n_runs); GGML_UNUSED(run_begin); GGML_UNUSED(run_gpu);
    GGML_UNUSED(ptr); GGML_UNUSED(host_access); GGML_UNUSED(release);
    GGML_LOG_ERROR("%s: placed buffers are not supported in this build\n", __func__);
    return false;
}

#endif // GGML_CUDA_PLACED_SUPPORTED
