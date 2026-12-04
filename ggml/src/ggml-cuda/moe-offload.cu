#include "moe-offload.cuh"
#include "common.cuh"

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <mutex>

#ifdef GGML_CUDA_MOE_OFFLOAD_SUPPORTED
#include <cerrno>
#include <cstring>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(GGML_CUDA_MOE_OFFLOAD_SUPPORTED) && defined(GGML_USE_VMM) && CUDA_VERSION >= 12020
#define GGML_CUDA_MOE_OFFLOAD_EGM
#endif

#if defined(GGML_CUDA_MOE_OFFLOAD_SUPPORTED) && CUDART_VERSION >= 12020
#define GGML_CUDA_MOE_OFFLOAD_UVM
#endif

static size_t ggml_cuda_moe_page_size() {
#ifdef GGML_CUDA_MOE_OFFLOAD_SUPPORTED
    return (size_t) sysconf(_SC_PAGESIZE);
#else
    return 4096;
#endif
}

size_t ggml_cuda_moe_gpu_bytes_estimate(ggml_cuda_moe_offload_rounding rounding, const bool * on_gpu, int64_t n_expert, size_t slab, size_t total) {
    const auto runs = ggml_cuda_moe_expert_runs(on_gpu, n_expert, slab, total);
    return ggml_cuda_moe_snap_runs(runs, total, ggml_cuda_moe_page_size(), rounding == GGML_CUDA_MOE_OFFLOAD_ROUNDING_GPU_UP).gpu_bytes_effective;
}

#ifndef GGML_CUDA_MOE_OFFLOAD_SUPPORTED

bool ggml_cuda_moe_alloc_tensor(
        int device, int physical_device, ggml_cuda_moe_offload_backend backend, ggml_cuda_moe_offload_rounding rounding,
        const bool * on_gpu, int64_t n_expert, size_t slab, size_t total,
        ggml_cuda_moe_alloc & out, std::string & err) {
    GGML_UNUSED_VARS(device, physical_device, backend, rounding, on_gpu, n_expert, slab, total, out);
    err = "MoE offload is only supported with CUDA on Linux";
    return false;
}

#else

static std::string ggml_cuda_moe_format(const char * fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return buf;
}

struct ggml_cuda_moe_device_info {
    bool   ats      = false;
    int    gpu_node = -1;
    int    cpu_node = -1;
    size_t page     = 0;
    size_t egm_gran = 0; // 0: egm not available
    std::string egm_note;
};

static int ggml_cuda_moe_first_cpu_node() {
    FILE * f = fopen("/sys/devices/system/node/has_cpu", "r");
    if (!f) {
        return -1;
    }
    int node = -1;
    if (fscanf(f, "%d", &node) != 1) {
        node = -1;
    }
    fclose(f);
    return node;
}

static void ggml_cuda_moe_probe_egm(int physical_device, ggml_cuda_moe_device_info & info) {
#ifdef GGML_CUDA_MOE_OFFLOAD_EGM
    if (info.cpu_node < 0) {
        info.egm_note = "no host NUMA node";
        return;
    }
    CUdevice cu_dev;
    if (cuDeviceGet(&cu_dev, physical_device) != CUDA_SUCCESS) {
        info.egm_note = "cuDeviceGet failed";
        return;
    }
    CUmemAllocationProp gpu_prop = {};
    gpu_prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    gpu_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    gpu_prop.location.id   = cu_dev;
    CUmemAllocationProp cpu_prop = {};
    cpu_prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    cpu_prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    cpu_prop.location.id   = info.cpu_node;

    size_t g_gpu = 0;
    size_t g_cpu = 0;
    if (cuMemGetAllocationGranularity(&g_gpu, &gpu_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS ||
        cuMemGetAllocationGranularity(&g_cpu, &cpu_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) {
        info.egm_note = "host NUMA granularity query failed";
        return;
    }
    const size_t gran = std::max(g_gpu, g_cpu);

    CUmemGenericAllocationHandle handle;
    const CUresult res = cuMemCreate(&handle, gran, &cpu_prop, 0);
    if (res != CUDA_SUCCESS) {
        const char * name = nullptr;
        cuGetErrorName(res, &name);
        info.egm_note = ggml_cuda_moe_format("cuMemCreate(HOST_NUMA %d) failed: %s", info.cpu_node, name ? name : "?");
        return;
    }
    cuMemRelease(handle);
    info.egm_gran = gran;
    info.egm_note = ggml_cuda_moe_format("granularity %zu", gran);
#else
    GGML_UNUSED(physical_device);
    info.egm_note = "not built (needs VMM and CUDA >= 12.2)";
#endif
}

static const ggml_cuda_moe_device_info & ggml_cuda_moe_get_device_info(int device, int physical_device) {
    static std::mutex mutex;
    static std::map<int, ggml_cuda_moe_device_info> infos;
    std::lock_guard<std::mutex> lock(mutex);

    auto it = infos.find(device);
    if (it != infos.end()) {
        return it->second;
    }

    ggml_cuda_moe_device_info info;
    info.page = ggml_cuda_moe_page_size();

    int pageable = 0;
    int host_pt  = 0;
    cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, physical_device);
    cudaDeviceGetAttribute(&host_pt,  cudaDevAttrPageableMemoryAccessUsesHostPageTables, physical_device);
    info.ats = pageable && host_pt;

    const char * cpu_node_src = "cudaDevAttrHostNumaId";
#if CUDART_VERSION >= 12020
    int v = -1;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrNumaId, physical_device) == cudaSuccess) {
        info.gpu_node = v;
    }
    v = -1;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrHostNumaId, physical_device) == cudaSuccess) {
        info.cpu_node = v;
    }
#endif
    (void) cudaGetLastError();
    if (info.cpu_node < 0) {
        info.cpu_node = ggml_cuda_moe_first_cpu_node();
        cpu_node_src  = "first node with CPUs";
    }

    ggml_cuda_moe_probe_egm(physical_device, info);
    (void) cudaGetLastError();

    GGML_LOG_INFO("%s: device %d: ats = %d, gpu numa node = %d, cpu numa node = %d (%s), page size = %zu, egm: %s\n",
        __func__, device, info.ats, info.gpu_node, info.cpu_node, cpu_node_src, info.page, info.egm_note.c_str());

    return infos.emplace(device, info).first->second;
}

static long ggml_cuda_moe_mbind(void * addr, size_t len, int node) {
    constexpr int bits = 8 * sizeof(unsigned long);
    unsigned long mask[16] = {};
    if (node < 0 || node >= 16 * bits) {
        errno = EINVAL;
        return -1;
    }
    mask[node / bits] |= 1UL << (node % bits);
    const int mpol_bind  = 2;
    const int mf_strict  = 1 << 0;
    const int mf_move    = 1 << 1;
    return syscall(SYS_mbind, addr, (unsigned long) len, mpol_bind, mask, (unsigned long) (16 * bits), (unsigned) (mf_strict | mf_move));
}

// fault the pages in now so that they follow the policy of their range
static bool ggml_cuda_moe_populate(char * addr, size_t len, size_t page) {
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
    if (madvise(addr, len, MADV_POPULATE_WRITE) == 0) {
        return true;
    }
    if (errno != EINVAL) {
        return false;
    }
    volatile char * p = addr;
    for (size_t off = 0; off < len; off += page) {
        p[off] = 0;
    }
    return true;
}

static bool ggml_cuda_moe_alloc_numa(
        const ggml_cuda_moe_device_info & info, bool gpu_up, const std::vector<ggml_cuda_moe_run> & runs, size_t total,
        ggml_cuda_moe_alloc & out, std::string & err) {
    if (!info.ats) {
        err = "numa: the GPU cannot access pageable memory through ATS";
        return false;
    }
    if (info.gpu_node < 0 || info.cpu_node < 0) {
        err = ggml_cuda_moe_format("numa: unknown NUMA node (gpu %d, cpu %d)", info.gpu_node, info.cpu_node);
        return false;
    }

    const ggml_cuda_moe_layout lay = ggml_cuda_moe_snap_runs(runs, total, info.page, gpu_up);

    void * base = mmap(nullptr, lay.mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) {
        err = ggml_cuda_moe_format("numa: mmap of %zu bytes failed: %s", lay.mapped, strerror(errno));
        return false;
    }
    char * p = (char *) base;
    GGML_ASSERT((uintptr_t) p % info.page == 0);

    for (const auto & r : lay.runs) {
        GGML_ASSERT(r.begin % info.page == 0 && (r.end - r.begin) % info.page == 0);
        const int node = r.gpu ? info.gpu_node : info.cpu_node;
        if (ggml_cuda_moe_mbind(p + r.begin, r.end - r.begin, node) != 0) {
            err = ggml_cuda_moe_format("numa: mbind([%zu, %zu), node %d) failed: %s", r.begin, r.end, node, strerror(errno));
            munmap(base, lay.mapped);
            return false;
        }
    }
    for (const auto & r : lay.runs) {
        if (!ggml_cuda_moe_populate(p + r.begin, r.end - r.begin, info.page)) {
            err = ggml_cuda_moe_format("numa: populating [%zu, %zu) on node %d failed: %s",
                r.begin, r.end, r.gpu ? info.gpu_node : info.cpu_node, strerror(errno));
            munmap(base, lay.mapped);
            return false;
        }
    }

    const size_t mapped = lay.mapped;
    out.ptr       = base;
    out.size      = mapped;
    out.gpu_bytes = lay.gpu_bytes_effective;
    out.release   = [base, mapped]() { munmap(base, mapped); };
    out.desc      = ggml_cuda_moe_format("nodes gpu %d / cpu %d, page %zu, rounding %s, %d runs, %d/%d boundaries moved, gpu bytes %+" PRId64 " vs requested",
        info.gpu_node, info.cpu_node, info.page, gpu_up ? "gpu-up" : "gpu-down", (int) lay.runs.size(),
        lay.n_boundaries_moved, lay.n_boundaries, (int64_t) lay.gpu_bytes_effective - (int64_t) lay.gpu_bytes_requested);
    return true;
}

static bool ggml_cuda_moe_alloc_uvm(
        const ggml_cuda_moe_device_info & info, int physical_device, bool gpu_up, const std::vector<ggml_cuda_moe_run> & runs, size_t total,
        ggml_cuda_moe_alloc & out, std::string & err) {
#ifdef GGML_CUDA_MOE_OFFLOAD_UVM
    if (info.cpu_node < 0) {
        err = "uvm: unknown CPU NUMA node";
        return false;
    }
    const ggml_cuda_moe_layout lay = ggml_cuda_moe_snap_runs(runs, total, info.page, gpu_up);

    void * base = nullptr;
    cudaError_t res = cudaMallocManaged(&base, lay.mapped, cudaMemAttachGlobal);
    if (res != cudaSuccess) {
        (void) cudaGetLastError();
        err = ggml_cuda_moe_format("uvm: cudaMallocManaged(%zu) failed: %s", lay.mapped, cudaGetErrorString(res));
        return false;
    }

    cudaMemLocation gpu_loc = {};
    gpu_loc.type = cudaMemLocationTypeDevice;
    gpu_loc.id   = physical_device;
    cudaMemLocation cpu_loc = {};
    cpu_loc.type = cudaMemLocationTypeHostNuma;
    cpu_loc.id   = info.cpu_node;

#if CUDART_VERSION >= 13000
#define GGML_CUDA_MOE_MEM_ADVISE   cudaMemAdvise
#define GGML_CUDA_MOE_MEM_PREFETCH cudaMemPrefetchAsync
#else
#define GGML_CUDA_MOE_MEM_ADVISE   cudaMemAdvise_v2
#define GGML_CUDA_MOE_MEM_PREFETCH cudaMemPrefetchAsync_v2
#endif
    char * p = (char *) base;
    for (const auto & r : lay.runs) {
        const size_t len = r.end - r.begin;
        const cudaMemLocation loc = r.gpu ? gpu_loc : cpu_loc;
        res = GGML_CUDA_MOE_MEM_ADVISE(p + r.begin, len, cudaMemAdviseSetPreferredLocation, loc);
        if (res == cudaSuccess) {
            res = GGML_CUDA_MOE_MEM_ADVISE(p + r.begin, len, cudaMemAdviseSetAccessedBy, gpu_loc);
        }
        if (res == cudaSuccess) {
            res = GGML_CUDA_MOE_MEM_PREFETCH(p + r.begin, len, loc, 0, cudaStreamPerThread);
        }
        if (res != cudaSuccess) {
            (void) cudaGetLastError();
            err = ggml_cuda_moe_format("uvm: advise/prefetch [%zu, %zu) failed: %s", r.begin, r.end, cudaGetErrorString(res));
            cudaFree(base);
            return false;
        }
    }
#undef GGML_CUDA_MOE_MEM_ADVISE
#undef GGML_CUDA_MOE_MEM_PREFETCH
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));

    out.ptr       = base;
    out.size      = lay.mapped;
    out.gpu_bytes = lay.gpu_bytes_effective;
    out.release   = [base]() { CUDA_CHECK(cudaFree(base)); };
    out.desc      = ggml_cuda_moe_format("advisory, cpu node %d, page %zu, rounding %s, %d runs, %d/%d boundaries moved",
        info.cpu_node, info.page, gpu_up ? "gpu-up" : "gpu-down", (int) lay.runs.size(), lay.n_boundaries_moved, lay.n_boundaries);
    return true;
#else
    GGML_UNUSED_VARS(info, physical_device, gpu_up, runs, total, out);
    err = "uvm: not built (needs CUDA >= 12.2)";
    return false;
#endif
}

static bool ggml_cuda_moe_alloc_egm(
        const ggml_cuda_moe_device_info & info, int physical_device, size_t slab, const std::vector<ggml_cuda_moe_run> & runs, size_t total,
        ggml_cuda_moe_alloc & out, std::string & err) {
#ifdef GGML_CUDA_MOE_OFFLOAD_EGM
    if (info.egm_gran == 0) {
        err = "egm: not available (" + info.egm_note + ")";
        return false;
    }
    const size_t gran = info.egm_gran;
    if (slab % gran != 0) {
        err = ggml_cuda_moe_format("egm: expert slab %zu is not a multiple of the EGM granularity %zu", slab, gran);
        return false;
    }
    const ggml_cuda_moe_layout lay = ggml_cuda_moe_snap_runs(runs, total, gran, true);
    GGML_ASSERT(lay.n_boundaries_moved == 0);

    CUmemAllocationProp gpu_prop = {};
    gpu_prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    gpu_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    gpu_prop.location.id   = physical_device;
    CUmemAllocationProp cpu_prop = {};
    cpu_prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    cpu_prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    cpu_prop.location.id   = info.cpu_node;

    CUdeviceptr base = 0;
    CUresult res = cuMemAddressReserve(&base, lay.mapped, gran, 0, 0);
    if (res != CUDA_SUCCESS) {
        err = ggml_cuda_moe_format("egm: cuMemAddressReserve(%zu) failed: %d", lay.mapped, (int) res);
        return false;
    }

    size_t mapped_end = 0;
    for (const auto & r : lay.runs) {
        const size_t len = r.end - r.begin;
        CUmemGenericAllocationHandle handle;
        res = cuMemCreate(&handle, len, r.gpu ? &gpu_prop : &cpu_prop, 0);
        if (res == CUDA_SUCCESS) {
            res = cuMemMap(base + r.begin, len, 0, handle, 0);
            cuMemRelease(handle);
        }
        if (res != CUDA_SUCCESS) {
            const char * name = nullptr;
            cuGetErrorName(res, &name);
            err = ggml_cuda_moe_format("egm: mapping [%zu, %zu) on %s failed: %s", r.begin, r.end, r.gpu ? "device" : "host NUMA", name ? name : "?");
            if (mapped_end > 0) {
                cuMemUnmap(base, mapped_end);
            }
            cuMemAddressFree(base, lay.mapped);
            return false;
        }
        mapped_end = r.end;
    }

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = physical_device;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    res = cuMemSetAccess(base, lay.mapped, &access, 1);
    if (res != CUDA_SUCCESS) {
        err = ggml_cuda_moe_format("egm: cuMemSetAccess failed: %d", (int) res);
        cuMemUnmap(base, lay.mapped);
        cuMemAddressFree(base, lay.mapped);
        return false;
    }

    const size_t mapped = lay.mapped;
    out.ptr       = (void *) base;
    out.size      = mapped;
    out.gpu_bytes = lay.gpu_bytes_effective;
    out.release   = [base, mapped]() {
        CU_CHECK(cuMemUnmap(base, mapped));
        CU_CHECK(cuMemAddressFree(base, mapped));
    };
    out.desc      = ggml_cuda_moe_format("host numa node %d, granularity %zu, %d runs", info.cpu_node, gran, (int) lay.runs.size());
    return true;
#else
    GGML_UNUSED_VARS(info, physical_device, slab, runs, total, out);
    err = "egm: not built (needs VMM and CUDA >= 12.2)";
    return false;
#endif
}

bool ggml_cuda_moe_alloc_tensor(
        int device, int physical_device, ggml_cuda_moe_offload_backend backend, ggml_cuda_moe_offload_rounding rounding,
        const bool * on_gpu, int64_t n_expert, size_t slab, size_t total,
        ggml_cuda_moe_alloc & out, std::string & err) {
    const ggml_cuda_moe_device_info & info = ggml_cuda_moe_get_device_info(device, physical_device);
    const std::vector<ggml_cuda_moe_run> runs = ggml_cuda_moe_expert_runs(on_gpu, n_expert, slab, total);
    const bool gpu_up = rounding == GGML_CUDA_MOE_OFFLOAD_ROUNDING_GPU_UP;

    std::string name;
    std::string reason;
    bool ok = false;
    switch (backend) {
        case GGML_CUDA_MOE_OFFLOAD_BACKEND_EGM:
            name   = "egm";
            reason = "forced";
            ok     = ggml_cuda_moe_alloc_egm(info, physical_device, slab, runs, total, out, err);
            break;
        case GGML_CUDA_MOE_OFFLOAD_BACKEND_NUMA:
            name   = "numa";
            reason = "forced";
            ok     = ggml_cuda_moe_alloc_numa(info, gpu_up, runs, total, out, err);
            break;
        case GGML_CUDA_MOE_OFFLOAD_BACKEND_UVM:
            name   = "uvm";
            reason = "forced";
            ok     = ggml_cuda_moe_alloc_uvm(info, physical_device, gpu_up, runs, total, out, err);
            break;
        case GGML_CUDA_MOE_OFFLOAD_BACKEND_AUTO:
            {
                if (info.egm_gran > 0 && slab % info.egm_gran == 0) {
                    name   = "egm";
                    reason = ggml_cuda_moe_format("slab %zu is a multiple of EGM granularity %zu", slab, info.egm_gran);
                    ok     = ggml_cuda_moe_alloc_egm(info, physical_device, slab, runs, total, out, err);
                    if (ok) {
                        break;
                    }
                    GGML_LOG_WARN("%s: %s, trying numa\n", __func__, err.c_str());
                    reason = "egm failed: " + err;
                } else if (info.egm_gran > 0) {
                    reason = ggml_cuda_moe_format("slab %zu is not a multiple of EGM granularity %zu", slab, info.egm_gran);
                } else {
                    reason = "egm not available: " + info.egm_note;
                }
                name = "numa";
                ok   = ggml_cuda_moe_alloc_numa(info, gpu_up, runs, total, out, err);
                if (!ok) {
                    err = "auto: no backend can place this tensor (" + reason + "; " + err + "); try --moe-offload-backend uvm";
                }
            } break;
        default:
            err = "unknown backend";
            return false;
    }
    if (ok) {
        out.desc = name + " (" + reason + "): " + out.desc;
    }
    return ok;
}

#endif // GGML_CUDA_MOE_OFFLOAD_SUPPORTED
