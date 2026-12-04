#include "placed-buffer.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__linux__) && CUDART_VERSION >= 12020
#define GGML_CUDA_PLACED_NUMA
#if defined(GGML_USE_VMM)
#define GGML_CUDA_PLACED_EGM
#endif
#endif

#ifdef GGML_CUDA_PLACED_NUMA
#include <cerrno>
#include <cstring>
#include <vector>

#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifdef GGML_CUDA_PLACED_NUMA

struct placed_numa_nodes {
    int device_node;
    int host_node;
};

// numa needs device memory exposed as a NUMA node and ATS, so that the device reads any host page in place
static bool placed_get_numa_nodes(int device, placed_numa_nodes & nodes) {
    const int id = ggml_cuda_info().devices[device].physical_device;
    int pageable = 0, ats = 0, config = 0, device_node = -1, host_node = -1;
    if (cudaDeviceGetAttribute(&pageable,    cudaDevAttrPageableMemoryAccess,                   id) != cudaSuccess ||
        cudaDeviceGetAttribute(&ats,         cudaDevAttrPageableMemoryAccessUsesHostPageTables, id) != cudaSuccess ||
        cudaDeviceGetAttribute(&config,      cudaDevAttrNumaConfig,                             id) != cudaSuccess ||
        cudaDeviceGetAttribute(&device_node, cudaDevAttrNumaId,                                 id) != cudaSuccess ||
        cudaDeviceGetAttribute(&host_node,   cudaDevAttrHostNumaId,                             id) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!pageable || !ats || config != cudaDeviceNumaConfigNumaNode || device_node < 0 || host_node < 0) {
        return false;
    }
    nodes = { device_node, host_node };
    return true;
}

static bool placed_mbind(void * addr, size_t len, int node) {
    constexpr int max_nodes = 1024;
    constexpr int bits = 8 * sizeof(unsigned long);
    if (node < 0 || node >= max_nodes) {
        GGML_LOG_ERROR("%s: NUMA node %d out of range\n", __func__, node);
        return false;
    }
    unsigned long mask[max_nodes / bits] = {};
    mask[node / bits] |= 1ul << (node % bits);
    // the kernel reads maxnode - 1 bits
    if (syscall(SYS_mbind, addr, len, MPOL_BIND, mask, (unsigned long) max_nodes + 1, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) {
        GGML_LOG_ERROR("%s: mbind(%p, %zu, node %d) failed: %s\n", __func__, addr, len, node, strerror(errno));
        return false;
    }
    return true;
}

// allocate the pages now, under the policy of the range
static bool placed_populate(char * addr, size_t len, size_t page) {
#ifdef MADV_POPULATE_WRITE
    if (madvise(addr, len, MADV_POPULATE_WRITE) == 0) {
        return true;
    }
    if (errno != EINVAL) {
        GGML_LOG_ERROR("%s: madvise(MADV_POPULATE_WRITE, %zu bytes) failed: %s\n", __func__, len, strerror(errno));
        return false;
    }
#endif
    for (size_t off = 0; off < len; off += page) {
        ((volatile char *) addr)[off] = 0;
    }
    return true;
}

// number of pages of the range that are not on node, or -1 on error
static int64_t placed_count_misplaced(char * addr, size_t len, size_t page, int node, int & other_node) {
    constexpr size_t batch = 65536;
    std::vector<void *> pages;
    std::vector<int> status;
    int64_t n_misplaced = 0;
    for (size_t off = 0; off < len; off += batch * page) {
        const size_t n = std::min(batch, (len - off) / page);
        pages.resize(n);
        status.assign(n, -1);
        for (size_t i = 0; i < n; ++i) {
            pages[i] = addr + off + i * page;
        }
        if (syscall(SYS_move_pages, 0, n, pages.data(), nullptr, status.data(), 0) != 0) {
            GGML_LOG_ERROR("%s: move_pages failed: %s\n", __func__, strerror(errno));
            return -1;
        }
        for (int s : status) {
            if (s != node) {
                other_node = s;
                n_misplaced++;
            }
        }
    }
    return n_misplaced;
}

static std::unique_ptr<ggml_cuda_placed_memory> placed_alloc_numa(int device, const ggml_backend_placed_run * runs, size_t n_runs) {
    placed_numa_nodes nodes;
    if (!placed_get_numa_nodes(device, nodes)) {
        GGML_LOG_ERROR("%s: the numa kind is not available on device %d\n", __func__, device);
        return nullptr;
    }
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t size = runs[n_runs - 1].end;

    void * addr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (addr == MAP_FAILED) {
        GGML_LOG_ERROR("%s: mmap of %zu bytes failed: %s\n", __func__, size, strerror(errno));
        return nullptr;
    }
    auto mem = std::make_unique<ggml_cuda_placed_memory>(GGML_BACKEND_PLACED_NUMA, device);
    mem->base = addr;
    mem->size = size;

    char * base = (char *) addr;
    for (size_t i = 0; i < n_runs; ++i) {
        const auto & r = runs[i];
        GGML_ASSERT(r.begin % page == 0 && r.end % page == 0 && r.end > r.begin);
        const int node = r.on_device ? nodes.device_node : nodes.host_node;
        if (!placed_mbind(base + r.begin, r.end - r.begin, node) || !placed_populate(base + r.begin, r.end - r.begin, page)) {
            return nullptr;
        }
    }
    for (size_t i = 0; i < n_runs; ++i) {
        const auto & r = runs[i];
        const int node = r.on_device ? nodes.device_node : nodes.host_node;
        int other_node = node;
        const int64_t n_misplaced = placed_count_misplaced(base + r.begin, r.end - r.begin, page, node, other_node);
        if (n_misplaced != 0) {
            GGML_LOG_ERROR("%s: %lld of %zu pages of [%zu, %zu) are not on NUMA node %d (e.g. status %d)\n", __func__,
                (long long) n_misplaced, (r.end - r.begin) / page, r.begin, r.end, node, other_node);
            return nullptr;
        }
    }
    return mem;
}

#endif // GGML_CUDA_PLACED_NUMA

#ifdef GGML_CUDA_PLACED_EGM

static bool placed_cu_ok(CUresult res, const char * what) {
    if (res == CUDA_SUCCESS) {
        return true;
    }
    const char * msg = nullptr;
    cuGetErrorString(res, &msg);
    GGML_LOG_ERROR("placed buffer: %s failed: %s\n", what, msg ? msg : "unknown error");
    return false;
}

static bool placed_egm_props(int device, CUmemAllocationProp & dev_prop, CUmemAllocationProp & host_prop) {
    const int id = ggml_cuda_info().devices[device].physical_device;
    int host_node = -1;
    if (!ggml_cuda_info().devices[device].vmm || cudaDeviceGetAttribute(&host_node, cudaDevAttrHostNumaId, id) != cudaSuccess || host_node < 0) {
        (void) cudaGetLastError();
        return false;
    }
    dev_prop = {};
    dev_prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    dev_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    dev_prop.location.id   = id;
    host_prop = {};
    host_prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    host_prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    host_prop.location.id   = host_node;
    return true;
}

static size_t placed_egm_granularity(int device) {
    CUmemAllocationProp dev_prop, host_prop;
    if (!placed_egm_props(device, dev_prop, host_prop)) {
        return 0;
    }
    size_t dev_gran = 0, host_gran = 0;
    if (cuMemGetAllocationGranularity(&dev_gran,  &dev_prop,  CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        cuMemGetAllocationGranularity(&host_gran, &host_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
        return 0;
    }
    return std::max(dev_gran, host_gran);
}

static std::unique_ptr<ggml_cuda_placed_memory> placed_alloc_egm(int device, const ggml_backend_placed_run * runs, size_t n_runs) {
    CUmemAllocationProp dev_prop, host_prop;
    const size_t gran = placed_egm_granularity(device);
    if (gran == 0 || !placed_egm_props(device, dev_prop, host_prop)) {
        GGML_LOG_ERROR("%s: the egm kind is not available on device %d\n", __func__, device);
        return nullptr;
    }
    ggml_cuda_set_device(device);

    const size_t size = runs[n_runs - 1].end;
    CUdeviceptr base = 0;
    if (!placed_cu_ok(cuMemAddressReserve(&base, size, gran, 0, 0), "cuMemAddressReserve")) {
        return nullptr;
    }
    auto mem = std::make_unique<ggml_cuda_placed_memory>(GGML_BACKEND_PLACED_EGM, device);
    mem->base = (void *) base;
    mem->size = size;

    for (size_t i = 0; i < n_runs; ++i) {
        const auto & r = runs[i];
        GGML_ASSERT(r.begin % gran == 0 && r.end % gran == 0 && r.end > r.begin && r.begin == mem->mapped);
        CUmemGenericAllocationHandle handle;
        if (!placed_cu_ok(cuMemCreate(&handle, r.end - r.begin, r.on_device ? &dev_prop : &host_prop, 0), r.on_device ? "cuMemCreate(device)" : "cuMemCreate(host NUMA)")) {
            return nullptr;
        }
        const bool mapped = placed_cu_ok(cuMemMap(base + r.begin, r.end - r.begin, 0, handle, 0), "cuMemMap");
        cuMemRelease(handle);
        if (!mapped) {
            return nullptr;
        }
        mem->mapped = r.end;
    }

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = dev_prop.location.id;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!placed_cu_ok(cuMemSetAccess(base, size, &access, 1), "cuMemSetAccess")) {
        return nullptr;
    }
    return mem;
}

#endif // GGML_CUDA_PLACED_EGM

ggml_cuda_placed_memory::~ggml_cuda_placed_memory() {
    if (base == nullptr) {
        return;
    }
    // the device may still read the memory
    ggml_cuda_set_device(device);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
    }
#ifdef GGML_CUDA_PLACED_EGM
    if (kind == GGML_BACKEND_PLACED_EGM) {
        if (mapped > 0) {
            placed_cu_ok(cuMemUnmap((CUdeviceptr) base, mapped), "cuMemUnmap");
        }
        placed_cu_ok(cuMemAddressFree((CUdeviceptr) base, size), "cuMemAddressFree");
    }
#endif
#ifdef GGML_CUDA_PLACED_NUMA
    if (kind == GGML_BACKEND_PLACED_NUMA && munmap(base, size) != 0) {
        GGML_LOG_ERROR("%s: munmap failed: %s\n", __func__, strerror(errno));
    }
#endif
}

size_t ggml_cuda_placed_granularity(int device, ggml_backend_placed_kind kind) {
    switch (kind) {
        case GGML_BACKEND_PLACED_EGM:
#ifdef GGML_CUDA_PLACED_EGM
            return placed_egm_granularity(device);
#else
            return 0;
#endif
        case GGML_BACKEND_PLACED_NUMA:
#ifdef GGML_CUDA_PLACED_NUMA
            {
                placed_numa_nodes nodes;
                return placed_get_numa_nodes(device, nodes) ? (size_t) sysconf(_SC_PAGESIZE) : 0;
            }
#else
            return 0;
#endif
    }
    GGML_UNUSED(device);
    return 0;
}

std::unique_ptr<ggml_cuda_placed_memory> ggml_cuda_placed_alloc(int device, ggml_backend_placed_kind kind, const ggml_backend_placed_run * runs, size_t n_runs) {
    if (n_runs == 0 || runs[0].begin != 0) {
        GGML_LOG_ERROR("%s: runs must start at 0\n", __func__);
        return nullptr;
    }
    const size_t gran = ggml_cuda_placed_granularity(device, kind);
    if (gran == 0) {
        GGML_LOG_ERROR("%s: placed kind %d is not available on device %d\n", __func__, (int) kind, device);
        return nullptr;
    }
    for (size_t i = 0; i < n_runs; ++i) {
        if ((i > 0 && runs[i].begin != runs[i - 1].end) || runs[i].end <= runs[i].begin || runs[i].begin % gran != 0 || runs[i].end % gran != 0) {
            GGML_LOG_ERROR("%s: run %zu [%zu, %zu) is empty, not contiguous or not aligned to %zu bytes\n", __func__, i, runs[i].begin, runs[i].end, gran);
            return nullptr;
        }
    }
    switch (kind) {
        case GGML_BACKEND_PLACED_EGM:
#ifdef GGML_CUDA_PLACED_EGM
            return placed_alloc_egm(device, runs, n_runs);
#else
            break;
#endif
        case GGML_BACKEND_PLACED_NUMA:
#ifdef GGML_CUDA_PLACED_NUMA
            return placed_alloc_numa(device, runs, n_runs);
#else
            break;
#endif
    }
    GGML_LOG_ERROR("%s: placed kind %d is not supported by this build\n", __func__, (int) kind);
    return nullptr;
}
