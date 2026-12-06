#include "placed-buffer.cuh"

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <climits>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__linux__) && CUDART_VERSION >= 12020
#define GGML_CUDA_PLACED_SUPPORTED
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

static const char * placed_kind_name(ggml_backend_placed_kind kind) {
    switch (kind) {
        case GGML_BACKEND_PLACED_AUTO: return "auto";
        case GGML_BACKEND_PLACED_NUMA: return "numa";
        case GGML_BACKEND_PLACED_EGM:  return "egm";
    }
    return "unknown";
}

// bytes placed in device and host memory by all live placed buffers, to detect leaks
struct placed_counters {
    std::atomic<int64_t> device_bytes {0};
    std::atomic<int64_t> host_bytes   {0};
    std::atomic<int64_t> buffers      {0};
};
static placed_counters g_placed_counters;

// the memory of a placed buffer: one VA range, each placed range backed by device or host memory
struct placed_region {
    size_t device_bytes = 0;
    size_t host_bytes   = 0;

    virtual ~placed_region() = default;
    virtual void * base() const = 0;
    virtual size_t size() const = 0;
    // back [offset + r.offset, offset + r.offset + r.size) with the memory of r
    virtual void place(size_t offset, const ggml_backend_placed_range & r) = 0;
    virtual void write(void * dst, const void * src, size_t n) = 0;
    virtual void read(void * dst, const void * src, size_t n) = 0;
    virtual void fill(void * dst, uint8_t value, size_t n) = 0;
    virtual void clear(uint8_t value) = 0;
    // log where the pages of [lo, hi) are (diagnostics, env GGML_CUDA_PLACED_VERIFY)
    virtual void verify(const char * when, size_t lo = 0, size_t hi = SIZE_MAX) const { GGML_UNUSED(when); GGML_UNUSED(lo); GGML_UNUSED(hi); }

    void count(const ggml_backend_placed_range & r) {
        (r.on_device ? device_bytes : host_bytes) += r.size;
        (r.on_device ? g_placed_counters.device_bytes : g_placed_counters.host_bytes) += (int64_t) r.size;
    }

    void uncount() {
        g_placed_counters.device_bytes -= (int64_t) device_bytes;
        g_placed_counters.host_bytes   -= (int64_t) host_bytes;
        GGML_ASSERT(g_placed_counters.device_bytes >= 0 && g_placed_counters.host_bytes >= 0);
    }
};

#ifdef GGML_CUDA_PLACED_SUPPORTED

static const char * mbind_errno_hint(int err) {
    switch (err) {
        case EINVAL: return "address or length not page aligned, or the node has no memory (driver in CDMM mode?)";
        case ENOMEM: return "out of kernel memory";
        case EIO:    return "pages could not be moved to the node";
        case EPERM:  return "permission denied";
        case EFAULT: return "range not mapped";
        default:     return "";
    }
}

// mmap + mbind; the device reads host pages and device-node pages in place via ATS
struct numa_region final : placed_region {
    char * ptr  = nullptr;
    size_t len  = 0;
    size_t page = 0;
    int dev_node  = -1;
    int host_node = -1;

    static std::unique_ptr<numa_region> create(size_t size, size_t page, int dev_node, int host_node) {
        auto r = std::make_unique<numa_region>();
        r->page      = page;
        r->len       = (size + page - 1) / page * page;
        r->dev_node  = dev_node;
        r->host_node = host_node;
        void * p = mmap(nullptr, r->len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            GGML_LOG_ERROR("%s: mmap(len=%zu) failed: %s\n", __func__, r->len, strerror(errno));
            return nullptr;
        }
        r->ptr = (char *) p;
        // no huge pages: one faulted before every range is bound (e.g. by the padding fill of an earlier tensor) can
        // cover later device ranges on the host node, and mbind does not move it (seen with 512 MiB THP on GH200)
        // GGML_CUDA_PLACED_ALLOW_THP=1 skips this (diagnostics only: shows that the regression test catches the bug)
        if (!getenv("GGML_CUDA_PLACED_ALLOW_THP") && madvise(r->ptr, r->len, MADV_NOHUGEPAGE) != 0) {
            GGML_LOG_ERROR("%s: madvise(addr=%p, len=%zu, MADV_NOHUGEPAGE) failed: %s\n", __func__, (void *) r->ptr, r->len, strerror(errno));
            return nullptr;
        }
        // gaps between tensors are never placed; keep them on the host node
        r->bind(r->ptr, r->len, host_node);
        return r;
    }

    std::vector<ggml_backend_placed_range> placed; // absolute offsets, for verify()

    ~numa_region() override {
        uncount();
        if (getenv("GGML_CUDA_PLACED_VERIFY")) {
            verify("at release");
        }
        if (ptr && munmap(ptr, len) != 0) {
            GGML_LOG_ERROR("%s: munmap(addr=%p, len=%zu) failed: %s\n", __func__, (void *) ptr, len, strerror(errno));
        }
    }

    void bind(void * addr, size_t n, int node) const {
        GGML_ASSERT((uintptr_t) addr % page == 0 && n % page == 0 && node >= 0 && node < 1023);
        unsigned long mask[16] = {0};
        mask[node / 64] |= 1UL << (node % 64);
        if (syscall(SYS_mbind, addr, n, MPOL_BIND, mask, sizeof(mask) * 8, MPOL_MF_STRICT | MPOL_MF_MOVE) != 0) {
            const int err = errno;
            GGML_ABORT("mbind(addr=%p, len=%zu, MPOL_BIND, node=%d) failed: %s (%s)", addr, n, node, strerror(err), mbind_errno_hint(err));
        }
    }

    void * base() const override { return ptr; }
    size_t size() const override { return len; }

    void place(size_t offset, const ggml_backend_placed_range & r) override {
        // pages that exist before the bind keep their node: report them
        std::vector<unsigned char> resident(r.size / page);
        if (mincore(ptr + offset + r.offset, r.size, resident.data()) == 0) {
            const size_t n = std::count_if(resident.begin(), resident.end(), [](unsigned char v) { return v & 1; });
            if (n > 0) {
                GGML_LOG_WARN("%s: %zu of %zu pages of a %s range at offset %zu are resident before placement and may stay on another node "
                    "(GGML_CUDA_PLACED_VERIFY=1 logs where they are)\n", __func__, n, resident.size(), r.on_device ? "device" : "host", offset + r.offset);
            }
        }
        bind(ptr + offset + r.offset, r.size, r.on_device ? dev_node : host_node);
        count(r);
        placed.push_back({ offset + r.offset, r.size, r.on_device });
    }

    // log where the pages of the placed ranges in [lo, hi) are now (env GGML_CUDA_PLACED_VERIFY)
    void verify(const char * when, size_t lo = 0, size_t hi = SIZE_MAX) const override {
        const size_t big = 2u << 20; // 2 MiB blocks: large folios cannot cross a range boundary
        // [device, host] x [on the bound node, on another node, not present]
        size_t n[2][3] = {};
        // pages on another node: first / last / interior page of their range, 2 MiB block crossing a range boundary
        size_t n_first = 0, n_last = 0, n_inner = 0, n_cross = 0;
        std::string samples;
        int n_samples = 0;
        std::vector<void *> pages;
        std::vector<int> status;
        for (const auto & r : placed) {
            if (r.offset + r.size <= lo || r.offset >= hi) {
                continue;
            }
            pages.clear();
            for (size_t off = r.offset; off < r.offset + r.size; off += page) {
                pages.push_back(ptr + off);
            }
            status.assign(pages.size(), INT_MIN);
            if (syscall(SYS_move_pages, 0, pages.size(), pages.data(), nullptr, status.data(), 0) != 0) {
                GGML_LOG_ERROR("%s: move_pages(n=%zu) failed: %s\n", __func__, pages.size(), strerror(errno));
                return;
            }
            const int want = r.on_device ? dev_node : host_node;
            for (size_t i = 0; i < status.size(); i++) {
                const int s = status[i];
                n[r.on_device ? 0 : 1][s == want ? 0 : s >= 0 ? 1 : 2]++;
                if (s == want || s < 0) {
                    continue;
                }
                const size_t off = r.offset + i * page;
                (i == 0 ? n_first : i + 1 == status.size() ? n_last : n_inner)++;
                n_cross += off / big * big < r.offset || off / big * big + big > r.offset + r.size;
                if (n_samples++ < 12) {
                    char buf[160];
                    snprintf(buf, sizeof(buf), " [off 0x%zx node %d, %s range 0x%zx+0x%zx page %zu/%zu]", off, s,
                        r.on_device ? "device" : "host", r.offset, r.size, i, status.size());
                    samples += buf;
                }
            }
        }
        const double MiB = page / 1048576.0;
        GGML_LOG_INFO("%s: %s: device ranges: %.2f MiB on node %d, %.2f MiB on other nodes, %.2f MiB not present; "
            "host ranges: %.2f MiB on node %d, %.2f MiB on other nodes, %.2f MiB not present\n", __func__, when,
            n[0][0] * MiB, dev_node, n[0][1] * MiB, n[0][2] * MiB, n[1][0] * MiB, host_node, n[1][1] * MiB, n[1][2] * MiB);
        if (n[0][1] + n[1][1] > 0) {
            GGML_LOG_INFO("%s: %s: misplaced pages: %zu first, %zu last, %zu interior of their range; %zu in a 2 MiB block crossing a range boundary;%s\n",
                __func__, when, n_first, n_last, n_inner, n_cross, samples.c_str());
        }
    }

    // CPU stores: the first touch allocates each page on its bound node
    void write(void * dst, const void * src, size_t n) override { memcpy(dst, src, n); }
    void read(void * dst, const void * src, size_t n) override { memcpy(dst, src, n); }
    void fill(void * dst, uint8_t value, size_t n) override { memset(dst, value, n); }
    void clear(uint8_t value) override { memset(ptr, value, len); }
};

#ifdef GGML_USE_VMM
static const char * cu_err_str(CUresult res) {
    const char * s = nullptr;
    cuGetErrorString(res, &s);
    return s ? s : "unknown error";
}

// CUDA VMM: each placed range is its own physical allocation in device or host NUMA memory, pinned
struct egm_region final : placed_region {
    CUdeviceptr ptr = 0;
    size_t len       = 0;
    size_t gran      = 0;
    int device       = -1;
    int physical     = -1;
    int host_node    = -1;
    std::vector<std::pair<size_t, size_t>> maps; // offset, size

    static std::unique_ptr<egm_region> create(size_t size, size_t gran, int device, int physical, int host_node) {
        auto r = std::make_unique<egm_region>();
        r->gran      = gran;
        r->len       = (size + gran - 1) / gran * gran;
        r->device    = device;
        r->physical  = physical;
        r->host_node = host_node;
        ggml_cuda_set_device(device);
        const CUresult res = cuMemAddressReserve(&r->ptr, r->len, gran, 0, 0);
        if (res != CUDA_SUCCESS) {
            GGML_LOG_ERROR("%s: cuMemAddressReserve(size=%zu, alignment=%zu) failed: %s\n", __func__, r->len, gran, cu_err_str(res));
            r->ptr = 0;
            return nullptr;
        }
        return r;
    }

    ~egm_region() override {
        uncount();
        if (!ptr) {
            return;
        }
        ggml_cuda_set_device(device);
        for (const auto & [off, n] : maps) {
            CU_CHECK(cuMemUnmap(ptr + off, n));
        }
        CU_CHECK(cuMemAddressFree(ptr, len));
    }

    void * base() const override { return (void *) ptr; }
    size_t size() const override { return len; }

    void place(size_t offset, const ggml_backend_placed_range & r) override {
        const size_t off = offset + r.offset;
        GGML_ASSERT(off % gran == 0 && r.size % gran == 0 && off + r.size <= len);
        ggml_cuda_set_device(device);

        CUmemAllocationProp prop = {};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = r.on_device ? CU_MEM_LOCATION_TYPE_DEVICE : CU_MEM_LOCATION_TYPE_HOST_NUMA;
        prop.location.id   = r.on_device ? physical : host_node;

        CUmemGenericAllocationHandle h;
        CUresult res = cuMemCreate(&h, r.size, &prop, 0);
        if (res != CUDA_SUCCESS) {
            GGML_ABORT("cuMemCreate(size=%zu, location=%s %d) failed: %s", r.size, r.on_device ? "device" : "host NUMA node", prop.location.id, cu_err_str(res));
        }
        res = cuMemMap(ptr + off, r.size, 0, h, 0);
        if (res != CUDA_SUCCESS) {
            GGML_ABORT("cuMemMap(offset=%zu, size=%zu) failed: %s", off, r.size, cu_err_str(res));
        }
        CU_CHECK(cuMemRelease(h)); // the mapping keeps the memory until cuMemUnmap
        maps.emplace_back(off, r.size);

        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id   = physical;
        access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        res = cuMemSetAccess(ptr + off, r.size, &access, 1);
        if (res != CUDA_SUCCESS) {
            GGML_ABORT("cuMemSetAccess(offset=%zu, size=%zu, device=%d) failed: %s", off, r.size, physical, cu_err_str(res));
        }
        count(r);
    }

    void write(void * dst, const void * src, size_t n) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice));
    }
    void read(void * dst, const void * src, size_t n) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost));
    }
    void fill(void * dst, uint8_t value, size_t n) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMemset(dst, value, n));
    }
    // only the mapped ranges, the gaps have no memory
    void clear(uint8_t value) override {
        for (const auto & [off, n] : maps) {
            fill((void *) (ptr + off), value, n);
        }
    }
};
#endif // GGML_USE_VMM

#endif // GGML_CUDA_PLACED_SUPPORTED

struct ggml_cuda_placed_buft_context {
    int device;
    int physical;
    ggml_backend_placed_kind kind; // NUMA or EGM
    std::string name;
    size_t granularity;
    int dev_node;
    int host_node;

    std::mutex mutex;
    std::unordered_map<const ggml_tensor *, std::vector<ggml_backend_placed_range>> ranges;
};

struct ggml_cuda_placed_buffer_context {
    std::unique_ptr<placed_region> region;
};

//
// buffer
//

static void ggml_cuda_placed_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_cuda_placed_buffer_context *) buffer->context;
    const size_t dev_bytes  = ctx->region->device_bytes;
    const size_t host_bytes = ctx->region->host_bytes;
    delete ctx;

    const int64_t n_live = --g_placed_counters.buffers;
    GGML_LOG_DEBUG("%s: %s: released %.2f MiB device, %.2f MiB host; live placed buffers %" PRId64 ": %.2f MiB device, %.2f MiB host\n",
        __func__, ggml_backend_buft_name(buffer->buft), dev_bytes / 1048576.0, host_bytes / 1048576.0, n_live,
        g_placed_counters.device_bytes / 1048576.0, g_placed_counters.host_bytes / 1048576.0);
    GGML_ASSERT(n_live > 0 || (g_placed_counters.device_bytes == 0 && g_placed_counters.host_bytes == 0));
    if (n_live == 0) {
        GGML_LOG_INFO("%s: all placed buffers released, 0 bytes live\n", __func__);
    }
}

static void * ggml_cuda_placed_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((ggml_cuda_placed_buffer_context *) buffer->context)->region->base();
}

static enum ggml_status ggml_cuda_placed_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != nullptr) {
        return GGML_STATUS_SUCCESS;
    }
    auto * ctx      = (ggml_cuda_placed_buffer_context *) buffer->context;
    auto * buft_ctx = (ggml_cuda_placed_buft_context *) buffer->buft->context;
    placed_region & region = *ctx->region;

    const size_t gran   = buft_ctx->granularity;
    const size_t offset = (char *) tensor->data - (char *) region.base();
    const size_t alloc  = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);
    const size_t total  = (alloc + gran - 1) / gran * gran;
    GGML_ASSERT(offset % gran == 0 && offset + total <= region.size());

    std::vector<ggml_backend_placed_range> ranges;
    {
        std::lock_guard<std::mutex> lock(buft_ctx->mutex);
        const auto it = buft_ctx->ranges.find(tensor);
        if (it != buft_ctx->ranges.end()) {
            ranges = it->second;
        }
    }
    if (ranges.empty()) {
        ranges.push_back({ 0, total, true });
    }

    size_t expect = 0;
    for (const auto & r : ranges) {
        if (r.offset != expect || r.size == 0 || r.offset % gran != 0 || r.size % gran != 0) {
            GGML_ABORT("%s: tensor %s: placed range [%zu, %zu) is not contiguous or not aligned to %zu", __func__, tensor->name, r.offset, r.offset + r.size, gran);
        }
        expect += r.size;
    }
    if (expect != total) {
        GGML_ABORT("%s: tensor %s: placed ranges cover %zu bytes, the tensor needs %zu", __func__, tensor->name, expect, total);
    }

    for (const auto & r : ranges) {
        region.place(offset, r);
    }

    // initialize padding to 0 to avoid possible NaN values, as the CUDA buffer does
    const size_t nbytes = ggml_nbytes(tensor);
    if (ggml_is_quantized(tensor->type) && alloc > nbytes) {
        region.fill((char *) tensor->data + nbytes, 0, alloc - nbytes);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_cuda_placed_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ((ggml_cuda_placed_buffer_context *) buffer->context)->region->fill((char *) tensor->data + offset, value, size);
}

static void ggml_cuda_placed_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    placed_region & region = *((ggml_cuda_placed_buffer_context *) buffer->context)->region;
    region.write((char *) tensor->data + offset, data, size);

    // GGML_CUDA_PLACED_VERIFY=2: also check each tensor once its data is written, before any GPU access
    static const bool verify_load = getenv("GGML_CUDA_PLACED_VERIFY") && std::string(getenv("GGML_CUDA_PLACED_VERIFY")) == "2";
    if (verify_load && offset + size == ggml_nbytes(tensor)) {
        const size_t toff = (char *) tensor->data - (char *) region.base();
        region.verify(tensor->name, toff, toff + ggml_backend_buft_get_alloc_size(buffer->buft, tensor));
    }
}

static void ggml_cuda_placed_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ((ggml_cuda_placed_buffer_context *) buffer->context)->region->read(data, (const char *) tensor->data + offset, size);
}

static void ggml_cuda_placed_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ((ggml_cuda_placed_buffer_context *) buffer->context)->region->clear(value);
}

static const ggml_backend_buffer_i ggml_cuda_placed_buffer_interface = {
    /* .free_buffer     = */ ggml_cuda_placed_buffer_free_buffer,
    /* .get_base        = */ ggml_cuda_placed_buffer_get_base,
    /* .init_tensor     = */ ggml_cuda_placed_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_cuda_placed_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_cuda_placed_buffer_set_tensor,
    /* .get_tensor      = */ ggml_cuda_placed_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_cuda_placed_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

//
// buffer type
//

static const char * ggml_cuda_placed_buft_get_name(ggml_backend_buffer_type_t buft) {
    return ((ggml_cuda_placed_buft_context *) buft->context)->name.c_str();
}

static ggml_backend_buffer_t ggml_cuda_placed_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * buft_ctx = (ggml_cuda_placed_buft_context *) buft->context;
    std::unique_ptr<placed_region> region;
#ifdef GGML_CUDA_PLACED_SUPPORTED
    if (buft_ctx->kind == GGML_BACKEND_PLACED_NUMA) {
        region = numa_region::create(size, buft_ctx->granularity, buft_ctx->dev_node, buft_ctx->host_node);
    }
#ifdef GGML_USE_VMM
    if (buft_ctx->kind == GGML_BACKEND_PLACED_EGM) {
        region = egm_region::create(size, buft_ctx->granularity, buft_ctx->device, buft_ctx->physical, buft_ctx->host_node);
    }
#endif
#endif
    if (!region) {
        GGML_LOG_ERROR("%s: %s: failed to allocate %.2f MiB\n", __func__, buft_ctx->name.c_str(), size / 1048576.0);
        return nullptr;
    }
    g_placed_counters.buffers++;
    auto * ctx = new ggml_cuda_placed_buffer_context { std::move(region) };
    return ggml_backend_buffer_init(buft, ggml_cuda_placed_buffer_interface, ctx, size);
}

static size_t ggml_cuda_placed_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return ((ggml_cuda_placed_buft_context *) buft->context)->granularity;
}

// same padding as the CUDA buffer type, so that the kernels may read past the end of quantized rows
static size_t ggml_cuda_placed_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const int device = ((ggml_cuda_placed_buft_context *) buft->context)->device;
    return ggml_backend_buft_get_alloc_size(ggml_backend_cuda_buffer_type(device), tensor);
}

static const ggml_backend_buffer_type_i ggml_cuda_placed_buft_interface = {
    /* .get_name         = */ ggml_cuda_placed_buft_get_name,
    /* .alloc_buffer     = */ ggml_cuda_placed_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ ggml_cuda_placed_buft_get_alignment,
    /* .get_max_size     = */ NULL,
    /* .get_alloc_size   = */ ggml_cuda_placed_buft_get_alloc_size,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ NULL,
};

bool ggml_backend_buft_is_cuda_placed(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_cuda_placed_buft_get_name;
}

ggml_backend_buffer_type_t ggml_cuda_placed_buffer_type_new(int device, int physical_device, ggml_backend_dev_t dev, enum ggml_backend_placed_kind kind) {
#ifndef GGML_CUDA_PLACED_SUPPORTED
    GGML_LOG_ERROR("%s: placed buffers need Linux and CUDA >= 12.2\n", __func__);
    GGML_UNUSED(device); GGML_UNUSED(physical_device); GGML_UNUSED(dev); GGML_UNUSED(kind);
    return nullptr;
#else
    ggml_cuda_set_device(device);

    int pageable = 0, ats = 0, numa_config = 0, numa_id = -1, host_numa = -1;
    CUDA_CHECK(cudaDeviceGetAttribute(&pageable,    cudaDevAttrPageableMemoryAccess, physical_device));
    CUDA_CHECK(cudaDeviceGetAttribute(&ats,         cudaDevAttrPageableMemoryAccessUsesHostPageTables, physical_device));
    CUDA_CHECK(cudaDeviceGetAttribute(&numa_config, cudaDevAttrNumaConfig, physical_device));
    CUDA_CHECK(cudaDeviceGetAttribute(&numa_id,     cudaDevAttrNumaId, physical_device));
    CUDA_CHECK(cudaDeviceGetAttribute(&host_numa,   cudaDevAttrHostNumaId, physical_device));

    std::string numa_why;
    if (pageable != 1 || ats != 1) {
        numa_why = "no ATS (pageableMemoryAccess=" + std::to_string(pageable) + ", usesHostPageTables=" + std::to_string(ats) + ")";
    } else if (numa_config != cudaDeviceNumaConfigNumaNode || numa_id < 0) {
        numa_why = "device memory is not a NUMA node (driver not in NUMA mode, e.g. CDMM)";
    } else if (host_numa < 0) {
        numa_why = "no host NUMA node";
    }

    size_t egm_gran = 0;
    std::string egm_why;
#ifdef GGML_USE_VMM
    if (host_numa < 0) {
        egm_why = "no host NUMA node";
    } else {
        CUdevice cu_dev;
        CU_CHECK(cuDeviceGet(&cu_dev, physical_device));
        int vmm = 0;
        CU_CHECK(cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev));
#if CUDA_VERSION >= 12090
        int vmm_host_numa = 0;
        CU_CHECK(cuDeviceGetAttribute(&vmm_host_numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev));
        vmm = vmm && vmm_host_numa;
#endif
        CUmemAllocationProp gp = {}, hp = {};
        gp.type = CU_MEM_ALLOCATION_TYPE_PINNED; gp.location.type = CU_MEM_LOCATION_TYPE_DEVICE;    gp.location.id = physical_device;
        hp.type = CU_MEM_ALLOCATION_TYPE_PINNED; hp.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA; hp.location.id = host_numa;
        size_t g1 = 0, g2 = 0;
        if (!vmm) {
            egm_why = "no VMM support for host NUMA memory";
        } else if (cuMemGetAllocationGranularity(&g1, &gp, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
                   cuMemGetAllocationGranularity(&g2, &hp, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
            egm_why = "cuMemGetAllocationGranularity failed for device or host NUMA memory";
        } else {
            egm_gran = std::max(g1, g2);
        }
    }
#else
    egm_why = "built with GGML_CUDA_NO_VMM";
#endif

    ggml_backend_placed_kind chosen = kind;
    if (kind == GGML_BACKEND_PLACED_AUTO) {
        chosen = numa_why.empty() ? GGML_BACKEND_PLACED_NUMA : egm_why.empty() ? GGML_BACKEND_PLACED_EGM : GGML_BACKEND_PLACED_AUTO;
    }
    const std::string & why = chosen == GGML_BACKEND_PLACED_NUMA ? numa_why : chosen == GGML_BACKEND_PLACED_EGM ? egm_why : numa_why;
    if (chosen == GGML_BACKEND_PLACED_AUTO || !why.empty()) {
        GGML_LOG_ERROR("%s: device %d: placed buffer kind %s not available: numa: %s; egm: %s\n", __func__, device, placed_kind_name(kind),
            numa_why.empty() ? "available" : numa_why.c_str(), egm_why.empty() ? "available" : egm_why.c_str());
        return nullptr;
    }

    auto * ctx = new ggml_cuda_placed_buft_context;
    ctx->device      = device;
    ctx->physical    = physical_device;
    ctx->kind        = chosen;
    ctx->name        = std::string(GGML_CUDA_NAME) + std::to_string(device) + "_" + placed_kind_name(chosen);
    ctx->granularity = chosen == GGML_BACKEND_PLACED_NUMA ? (size_t) sysconf(_SC_PAGESIZE) : egm_gran;
    ctx->dev_node    = numa_id;
    ctx->host_node   = host_numa;

    GGML_LOG_INFO("%s: %s: kind %s (requested %s%s%s), granularity %zu bytes, device NUMA node %d, host NUMA node %d\n", __func__,
        ctx->name.c_str(), placed_kind_name(chosen), placed_kind_name(kind),
        kind == GGML_BACKEND_PLACED_AUTO && chosen == GGML_BACKEND_PLACED_EGM ? "; numa: " : "",
        kind == GGML_BACKEND_PLACED_AUTO && chosen == GGML_BACKEND_PLACED_EGM ? numa_why.c_str() : "",
        ctx->granularity, numa_id, host_numa);

    return new ggml_backend_buffer_type { ggml_cuda_placed_buft_interface, dev, ctx };
#endif // GGML_CUDA_PLACED_SUPPORTED
}

void ggml_cuda_placed_buffer_type_free(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr) {
        return;
    }
    GGML_ASSERT(ggml_backend_buft_is_cuda_placed(buft));
    delete (ggml_cuda_placed_buft_context *) buft->context;
    delete buft;
}

void ggml_cuda_placed_buffer_type_set_ranges(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor,
        const ggml_backend_placed_range * ranges, size_t n_ranges) {
    GGML_ASSERT(ggml_backend_buft_is_cuda_placed(buft));
    auto * ctx = (ggml_cuda_placed_buft_context *) buft->context;
    std::lock_guard<std::mutex> lock(ctx->mutex);
    ctx->ranges[tensor].assign(ranges, ranges + n_ranges);
}
