#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

// placed buffers: one virtual range of a CUDA buffer type whose parts are in device memory or in host memory read directly by the GPU
// get the functions with ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_placed_info") and "ggml_backend_cuda_placed_alloc_buffer"
enum ggml_cuda_placed_backend {
    GGML_CUDA_PLACED_EGM  = 1, // VMM chunks with device or host NUMA physical memory
    GGML_CUDA_PLACED_NUMA = 2, // mmap + mbind to the GPU or CPU NUMA node, needs ATS
    GGML_CUDA_PLACED_UVM  = 3, // managed memory with preferred location advice
};

struct ggml_cuda_placed_info {
    int    device;
    bool   egm;           // host NUMA VMM allocations work on this device
    bool   numa;          // ATS and a GPU memory NUMA node
    bool   uvm;           // concurrent managed access
    size_t egm_gran;      // VMM granularity of device and host NUMA chunks
    size_t page_size;     // system page size
    int    gpu_numa_node; // NUMA node of the device memory, -1 if none
    int    cpu_numa_node; // NUMA node of the host memory near the device, -1 if unknown
};

// returns false if buft is not a CUDA device buffer type
typedef bool (*ggml_backend_cuda_placed_info_t)(ggml_backend_buffer_type_t buft, struct ggml_cuda_placed_info * info);

// run i is [run_begin[i], run_begin[i+1]) and the last run ends at size
// size and run_begin must be multiples of egm_gran for EGM and of page_size for NUMA and UVM, run_begin[0] must be 0
// returns NULL on failure
typedef ggml_backend_buffer_t (*ggml_backend_cuda_placed_alloc_buffer_t)(ggml_backend_buffer_type_t buft, enum ggml_cuda_placed_backend backend,
        size_t size, int n_runs, const size_t * run_begin, const bool * run_gpu);

#ifdef  __cplusplus
}
#endif
