#include "placed.cuh"

#ifdef GGML_CUDA_PLACED_SUPPORTED

#include "common.cuh"

#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <string>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

static std::atomic<size_t> g_placed_mapped_bytes   {0};
static std::atomic<size_t> g_placed_unmapped_bytes {0};

size_t ggml_cuda_placed_page_size() {
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    return page;
}

size_t ggml_cuda_placed_live_bytes() {
    return g_placed_mapped_bytes.load() - g_placed_unmapped_bytes.load();
}

static const char * ggml_cuda_placed_mbind_hint(int err) {
    switch (err) {
        case EINVAL: return "address or length not page aligned, or invalid node mask";
        case EIO:    return "pages that already exist could not be moved to the node";
        case ENOMEM: return "not enough kernel memory";
        case EFAULT: return "range not fully mapped";
        case EPERM:  return "operation not permitted";
        default:     return "";
    }
}

static size_t ggml_cuda_placed_node_mem_total(int node) {
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        const size_t pos = line.find("MemTotal:");
        if (pos != std::string::npos) {
            return std::stoull(line.substr(pos + 9)) * 1024;
        }
    }
    return 0;
}

bool ggml_cuda_placed_get_nodes(int device, int & device_node, int & host_node) {
#if CUDART_VERSION >= 12020
    auto attr = [device](cudaDeviceAttr a, const char * name, int & value) {
        const cudaError_t err = cudaDeviceGetAttribute(&value, a, device);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: cudaDeviceGetAttribute(%s, device %d) failed: %s\n", __func__, name, device, cudaGetErrorString(err));
            return false;
        }
        return true;
    };

    int pageable = 0, ats = 0, numa_config = 0;
    if (!attr(cudaDevAttrPageableMemoryAccess,                   "cudaDevAttrPageableMemoryAccess",                   pageable) ||
        !attr(cudaDevAttrPageableMemoryAccessUsesHostPageTables, "cudaDevAttrPageableMemoryAccessUsesHostPageTables", ats)      ||
        !attr(cudaDevAttrNumaConfig,                             "cudaDevAttrNumaConfig",                             numa_config) ||
        !attr(cudaDevAttrNumaId,                                 "cudaDevAttrNumaId",                                 device_node) ||
        !attr(cudaDevAttrHostNumaId,                             "cudaDevAttrHostNumaId",                             host_node)) {
        return false;
    }
    if (!pageable || !ats) {
        GGML_LOG_ERROR("%s: device %d cannot read pageable host memory through the host page tables (pageableMemoryAccess=%d, usesHostPageTables=%d): needs ATS, e.g. GH200\n",
            __func__, device, pageable, ats);
        return false;
    }
    if (numa_config != cudaDeviceNumaConfigNumaNode || device_node < 0 || ggml_cuda_placed_node_mem_total(device_node) == 0) {
        GGML_LOG_ERROR("%s: the memory of device %d is not a NUMA node with memory (numaConfig=%d, numaId=%d): "
            "the driver must be in NUMA mode (options nvidia NVreg_CoherentGPUMemoryMode=numa), not CDMM\n",
            __func__, device, numa_config, device_node);
        return false;
    }
    if (host_node < 0) {
        GGML_LOG_ERROR("%s: device %d has no host NUMA node (hostNumaId=%d)\n", __func__, device, host_node);
        return false;
    }
    return true;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(device_node);
    GGML_UNUSED(host_node);
    GGML_LOG_ERROR("%s: placed buffers need CUDA 12.2 or newer\n", __func__);
    return false;
#endif // CUDART_VERSION >= 12020
}

std::unique_ptr<ggml_cuda_placed_mapping> ggml_cuda_placed_mapping::create(size_t size, int device_node, int host_node) {
    const size_t page = ggml_cuda_placed_page_size();
    GGML_ASSERT(size > 0 && size % page == 0);
    GGML_ASSERT(device_node >= 0 && host_node >= 0);

    void * data = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (data == MAP_FAILED) {
        GGML_LOG_ERROR("%s: mmap(size = %zu) failed: %s\n", __func__, size, strerror(errno));
        return nullptr;
    }
    // before any mbind or touch: a transparent huge page faulted early keeps all its pages on one node
    if (madvise(data, size, MADV_NOHUGEPAGE) != 0) {
        GGML_LOG_ERROR("%s: madvise(%p, %zu, MADV_NOHUGEPAGE) failed: %s\n", __func__, data, size, strerror(errno));
        munmap(data, size);
        return nullptr;
    }
    g_placed_mapped_bytes += size;
    return std::unique_ptr<ggml_cuda_placed_mapping>(new ggml_cuda_placed_mapping((char *) data, size, device_node, host_node));
}

ggml_cuda_placed_mapping::~ggml_cuda_placed_mapping() {
    verify("before unmap");
    if (munmap(data, size) != 0) {
        GGML_LOG_ERROR("%s: munmap(%p, %zu) failed: %s\n", __func__, (void *) data, size, strerror(errno));
        return;
    }
    g_placed_unmapped_bytes += size;
    GGML_LOG_DEBUG("%s: unmapped %.2f MiB, %.2f MiB still mapped by placed buffers\n", __func__, size/1024.0/1024.0, ggml_cuda_placed_live_bytes()/1024.0/1024.0);
}

bool ggml_cuda_placed_mapping::bind(size_t offset, const std::vector<ggml_cuda_placed_range> & ranges, const char * name) {
    const size_t page = ggml_cuda_placed_page_size();
    GGML_ASSERT(offset % page == 0);

    std::vector<unsigned char> resident;
    for (const ggml_cuda_placed_range & r : ranges) {
        const size_t begin = offset + r.begin;
        const size_t len   = r.end - r.begin;
        GGML_ASSERT(r.begin % page == 0 && len % page == 0 && len > 0);
        GGML_ASSERT(begin + len <= size);
        GGML_ASSERT(bound.empty() || bound.back().end <= begin);

        char * addr = data + begin;
        const int node = r.on_device ? device_node : host_node;

        resident.assign(len / page, 0);
        if (mincore(addr, len, resident.data()) == 0) {
            const size_t n_resident = std::count_if(resident.begin(), resident.end(), [](unsigned char v) { return v & 1; });
            if (n_resident > 0) {
                GGML_LOG_WARN("%s: %s: %zu pages at offset %zu are resident before mbind, they may stay on the wrong node\n", __func__, name, n_resident, begin);
            }
        }

        std::vector<unsigned long> mask(node / (8*sizeof(unsigned long)) + 1, 0);
        mask[node / (8*sizeof(unsigned long))] |= 1UL << (node % (8*sizeof(unsigned long)));
        const unsigned long maxnode = mask.size()*8*sizeof(unsigned long) + 1;
        if (syscall(SYS_mbind, addr, len, MPOL_BIND, mask.data(), maxnode, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) {
            const int err = errno;
            GGML_LOG_ERROR("%s: %s: mbind(%p, %zu, MPOL_BIND, node %d) failed: %s (%s)\n", __func__, name, (void *) addr, len, node, strerror(err), ggml_cuda_placed_mbind_hint(err));
            return false;
        }
        // fault the pages in now, so that a full node gives an error here instead of SIGBUS on first touch
        if (madvise(addr, len, MADV_POPULATE_WRITE) != 0) {
            const int err = errno;
            if (err != EINVAL) {
                GGML_LOG_ERROR("%s: %s: madvise(%p, %zu, MADV_POPULATE_WRITE) on node %d failed: %s%s\n", __func__, name, (void *) addr, len, node, strerror(err),
                    err == ENOMEM || err == EFAULT ? " (not enough free memory on the node?)" : "");
                return false;
            }
            GGML_LOG_DEBUG("%s: MADV_POPULATE_WRITE not supported by the kernel, pages are faulted in on first touch\n", __func__);
        }
        bound.push_back({ begin, begin + len, r.on_device });
    }
    return true;
}

size_t ggml_cuda_placed_mapping::verify(const char * when) const {
    const size_t page = ggml_cuda_placed_page_size();
    constexpr size_t batch = 16384;
    constexpr int    n_samples = 4;

    std::vector<void *> pages;
    std::vector<int>    status;
    size_t n_misplaced = 0, n_absent = 0, n_pages = 0;
    std::string samples;

    for (const ggml_cuda_placed_range & r : bound) {
        const int node = r.on_device ? device_node : host_node;
        for (size_t off = r.begin; off < r.end; off += batch*page) {
            const size_t n = std::min(batch, (r.end - off) / page);
            pages.resize(n);
            status.assign(n, 0);
            for (size_t i = 0; i < n; ++i) {
                pages[i] = data + off + i*page;
            }
            if (syscall(SYS_move_pages, 0, n, pages.data(), nullptr, status.data(), 0) != 0) {
                GGML_LOG_ERROR("%s: move_pages(%zu pages at %p) failed: %s\n", __func__, n, pages[0], strerror(errno));
                return SIZE_MAX;
            }
            for (size_t i = 0; i < n; ++i) {
                if (status[i] == node) {
                    continue;
                }
                if (status[i] == -ENOENT) {
                    n_absent++;
                } else {
                    n_misplaced++;
                }
                if (n_misplaced + n_absent <= n_samples) {
                    samples += " " + std::to_string(off + i*page) + (status[i] == -ENOENT ? std::string(":absent") : status[i] < 0 ? ":errno" + std::to_string(-status[i]) : ":node" + std::to_string(status[i]));
                }
            }
            n_pages += n;
        }
    }

    if (n_misplaced > 0 || n_absent > 0) {
        GGML_LOG_WARN("%s: %s: %zu of %zu pages on the wrong node and %zu not resident (offset:state%s)\n", __func__, when, n_misplaced, n_pages, n_absent, samples.c_str());
    } else {
        GGML_LOG_DEBUG("%s: %s: all %zu pages on their node\n", __func__, when, n_pages);
    }
    return n_misplaced;
}

size_t ggml_cuda_placed_mapping::bound_bytes(bool on_device) const {
    size_t n = 0;
    for (const ggml_cuda_placed_range & r : bound) {
        n += r.on_device == on_device ? r.end - r.begin : 0;
    }
    return n;
}

#endif // GGML_CUDA_PLACED_SUPPORTED
