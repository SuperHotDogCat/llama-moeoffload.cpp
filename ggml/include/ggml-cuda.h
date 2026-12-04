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

// MoE expert offload buffer type (Linux, CUDA only)
// each expert slab (ne[2] = expert) of a placed tensor is backed by GPU memory or by CPU NUMA memory that the GPU reads in place (e.g. GH200 over NVLink-C2C)
// get these functions with ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_offload_buft_new") and "..._buft_free"
enum ggml_cuda_moe_offload_backend {
    GGML_CUDA_MOE_OFFLOAD_BACKEND_AUTO = 0, // per tensor: egm if the expert slab is a multiple of the EGM granularity, else numa
    GGML_CUDA_MOE_OFFLOAD_BACKEND_EGM  = 1, // cuMemCreate with CU_MEM_LOCATION_TYPE_HOST_NUMA
    GGML_CUDA_MOE_OFFLOAD_BACKEND_NUMA = 2, // mmap + mbind, GPU access over ATS
    GGML_CUDA_MOE_OFFLOAD_BACKEND_UVM  = 3, // cudaMallocManaged + cudaMemAdvise
};

// how a page that holds bytes of a GPU expert and of a CPU expert is placed (numa and uvm backends)
enum ggml_cuda_moe_offload_rounding {
    GGML_CUDA_MOE_OFFLOAD_ROUNDING_GPU_UP   = 0, // page goes to GPU memory
    GGML_CUDA_MOE_OFFLOAD_ROUNDING_GPU_DOWN = 1, // page goes to CPU memory
};

// fill on_gpu[0..tensor->ne[2]) and return true to place the tensor per expert
// return false to keep the whole tensor in GPU memory
typedef bool (*ggml_cuda_moe_offload_placement_t)(const struct ggml_tensor * tensor, bool * on_gpu, void * user_data);

struct ggml_cuda_moe_offload_params {
    enum ggml_cuda_moe_offload_backend  backend;
    enum ggml_cuda_moe_offload_rounding rounding;
    ggml_cuda_moe_offload_placement_t   placement;
    void *                              user_data;
};

typedef ggml_backend_buffer_type_t (*ggml_backend_cuda_moe_offload_buft_new_t)(ggml_backend_dev_t dev, const struct ggml_cuda_moe_offload_params * params);
typedef void                       (*ggml_backend_cuda_moe_offload_buft_free_t)(ggml_backend_buffer_type_t buft);

#ifdef  __cplusplus
}
#endif
