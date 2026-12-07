#pragma once

// placed buffers: tensors split along ne[2] (experts) between device memory and host memory that the device reads in place
// (NVLink-C2C with ATS, e.g. GH200, with the driver in NUMA mode so that the device memory is a NUMA node)
// this header is plain C++ so that the page range logic can be tested without a GPU

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_cuda_placed_range {
    size_t begin;     // byte offset from the start of the tensor, multiple of the page size
    size_t end;       // exclusive, multiple of the page size
    bool   on_device;
};

// which side gets a page shared by a device expert and a host expert
enum ggml_cuda_placed_rounding {
    GGML_CUDA_PLACED_ROUNDING_DEVICE_UP,   // device runs grow outward: every device expert is fully in device memory, device bytes may exceed the request by one page per boundary
    GGML_CUDA_PLACED_ROUNDING_DEVICE_DOWN, // device runs shrink inward: device bytes never exceed the request
};

static constexpr ggml_cuda_placed_rounding GGML_CUDA_PLACED_ROUNDING = GGML_CUDA_PLACED_ROUNDING_DEVICE_UP;

// splits the bytes [0, size) of a tensor into page-aligned ranges, where expert e is the bytes [e*slab, (e+1)*slab)
// size must be a multiple of page and at least n_expert*slab; the bytes after the last expert go with the last expert
// the result is sorted, without gaps or overlaps, covers [0, size), and adjacent ranges alternate between device and host
// a run of experts shorter than a page can vanish: its bytes then follow the neighbouring run
static inline std::vector<ggml_cuda_placed_range> ggml_cuda_placed_ranges(
        const bool * expert_on_device, int64_t n_expert, size_t slab, size_t size, size_t page, ggml_cuda_placed_rounding rounding) {
    std::vector<ggml_cuda_placed_range> ranges;
    if (size == 0 || n_expert <= 0 || page == 0 || size % page != 0 || size < (size_t) n_expert*slab) {
        return ranges;
    }

    size_t begin = 0;
    for (int64_t e = 0; e < n_expert; ) {
        const bool on_device = expert_on_device[e];
        int64_t e_end = e + 1;
        while (e_end < n_expert && expert_on_device[e_end] == on_device) {
            e_end++;
        }

        size_t end = size;
        if (e_end < n_expert) {
            const size_t boundary = (size_t) e_end*slab;
            const bool round_up = on_device == (rounding == GGML_CUDA_PLACED_ROUNDING_DEVICE_UP);
            end = round_up ? (boundary + page - 1) / page * page : boundary / page * page;
            end = end < begin ? begin : end;
        }

        if (end > begin) {
            if (!ranges.empty() && ranges.back().on_device == on_device) {
                ranges.back().end = end;
            } else {
                ranges.push_back({ begin, end, on_device });
            }
        }
        begin = end;
        e = e_end;
    }

    return ranges;
}

#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_PLACED_SUPPORTED
#endif

#ifdef GGML_CUDA_PLACED_SUPPORTED
#include <memory>

// one anonymous mapping whose ranges are bound to the device NUMA node or to the host NUMA node
// the only owner of the mapping: the destructor checks the placement of every page once more, then unmaps
class ggml_cuda_placed_mapping {
public:
    // size must be a multiple of the page size; returns nullptr and logs the failed call
    static std::unique_ptr<ggml_cuda_placed_mapping> create(size_t size, int device_node, int host_node);
    ~ggml_cuda_placed_mapping();

    ggml_cuda_placed_mapping(const ggml_cuda_placed_mapping &) = delete;
    ggml_cuda_placed_mapping & operator=(const ggml_cuda_placed_mapping &) = delete;

    char * base() const { return data; }

    // binds the ranges of the tensor at offset to their nodes, then faults the pages in
    // must be called before any page of these ranges is touched; returns false and logs the failed call
    bool bind(size_t offset, const std::vector<ggml_cuda_placed_range> & ranges, const char * name);

    // number of bound pages that are not on the node of their range, logged with sample offsets
    size_t verify(const char * when) const;

    size_t bound_bytes(bool on_device) const;

private:
    ggml_cuda_placed_mapping(char * data, size_t size, int device_node, int host_node) :
        data(data), size(size), device_node(device_node), host_node(host_node) {}

    char * data;
    size_t size;
    int    device_node;
    int    host_node;
    std::vector<ggml_cuda_placed_range> bound; // offsets from data
};

// page size of the mappings
size_t ggml_cuda_placed_page_size();

// bytes mapped and not yet unmapped by all placed mappings of the process
size_t ggml_cuda_placed_live_bytes();

// the NUMA nodes of the memory of device and of the host memory closest to it
// returns false and logs the missing requirement if the device cannot read placed host memory in place
bool ggml_cuda_placed_get_nodes(int device, int & device_node, int & host_node);
#endif // GGML_CUDA_PLACED_SUPPORTED
