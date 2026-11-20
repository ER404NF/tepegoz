#include "ml_backend_internal.h"

#include <cuda_runtime_api.h>
#include <cublasLt.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef struct {
    int fail_next_gemm;
} ml_cuda_context;

static ml_backend_status ml_cuda_runtime_status(cudaError_t status) {
    switch (status) {
        case cudaSuccess: return ML_BACKEND_STATUS_OK;
        case cudaErrorInvalidValue: return ML_BACKEND_STATUS_INVALID_ARGUMENT;
        case cudaErrorMemoryAllocation:
            return ML_BACKEND_STATUS_OUT_OF_MEMORY;
        case cudaErrorInvalidDevice:
            return ML_BACKEND_STATUS_INVALID_DEVICE;
        case cudaErrorNoDevice:
        case cudaErrorInsufficientDriver:
        case cudaErrorInitializationError:
            return ML_BACKEND_STATUS_UNAVAILABLE;
        default: return ML_BACKEND_STATUS_DEVICE_ERROR;
    }
}

static ml_backend_status ml_cuda_copy_status(cudaError_t status) {
    ml_backend_status mapped = ml_cuda_runtime_status(status);
    if (mapped == ML_BACKEND_STATUS_OK ||
        mapped == ML_BACKEND_STATUS_OUT_OF_MEMORY ||
        mapped == ML_BACKEND_STATUS_INVALID_DEVICE ||
        mapped == ML_BACKEND_STATUS_UNAVAILABLE)
        return mapped;
    return ML_BACKEND_STATUS_COPY_FAILED;
}

static ml_backend_status ml_cuda_sync_status(cudaError_t status) {
    ml_backend_status mapped = ml_cuda_runtime_status(status);
    if (mapped == ML_BACKEND_STATUS_OK ||
        mapped == ML_BACKEND_STATUS_INVALID_DEVICE ||
        mapped == ML_BACKEND_STATUS_UNAVAILABLE)
        return mapped;
    return ML_BACKEND_STATUS_SYNCHRONIZATION_FAILED;
}

static ml_backend_status ml_cublas_status(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS: return ML_BACKEND_STATUS_OK;
        case CUBLAS_STATUS_ALLOC_FAILED:
            return ML_BACKEND_STATUS_OUT_OF_MEMORY;
        case CUBLAS_STATUS_INVALID_VALUE:
            return ML_BACKEND_STATUS_INVALID_ARGUMENT;
        default: return ML_BACKEND_STATUS_DEVICE_ERROR;
    }
}

static ml_backend_status ml_cuda_select(const ml_backend* backend) {
    return ml_cuda_runtime_status(cudaSetDevice(backend->_device_index));
}

static ml_backend_status ml_cuda_allocate(ml_backend* backend,
                                           size_t size_bytes,
                                           void** out_handle) {
    ml_backend_status status = ml_cuda_select(backend);
    void* allocation = nullptr;
    cudaError_t runtime_status;
    if (status != ML_BACKEND_STATUS_OK) return status;
    runtime_status = cudaMalloc(&allocation, size_bytes);
    if (runtime_status != cudaSuccess) (void)cudaGetLastError();
    if (runtime_status == cudaErrorInvalidValue)
        status = ML_BACKEND_STATUS_OUT_OF_MEMORY;
    else
        status = ml_cuda_runtime_status(runtime_status);
    if (status == ML_BACKEND_STATUS_OK) *out_handle = allocation;
    return status;
}

static ml_backend_status ml_cuda_release(ml_backend* backend, void* handle) {
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    return ml_cuda_runtime_status(cudaFree(handle));
}

static ml_backend_status ml_cuda_copy_to_device(ml_backend* backend,
                                                 void* destination,
                                                 size_t destination_offset,
                                                 const void* source,
                                                 size_t size_bytes) {
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    return ml_cuda_copy_status(cudaMemcpy(
        static_cast<unsigned char*>(destination) + destination_offset,
        source,
        size_bytes,
        cudaMemcpyHostToDevice));
}

static ml_backend_status ml_cuda_copy_to_host(ml_backend* backend,
                                               void* destination,
                                               const void* source,
                                               size_t source_offset,
                                               size_t size_bytes) {
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    return ml_cuda_copy_status(cudaMemcpy(
        destination,
        static_cast<const unsigned char*>(source) + source_offset,
        size_bytes,
        cudaMemcpyDeviceToHost));
}

static ml_backend_status ml_cuda_synchronize(ml_backend* backend) {
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    return ml_cuda_sync_status(cudaDeviceSynchronize());
}

static ml_backend_status ml_cuda_gemm_f32(ml_backend* backend,
                                           const void* a,
                                           const void* b,
                                           ml_device_buffer* c,
                                           size_t m,
                                           size_t n,
                                           size_t k) {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;
    cublasLtMatrixLayout_t b_layout = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    cublasLtMatmulHeuristicResult_t heuristic;
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    size_t workspace_bytes = 0u;
    size_t result_bytes = m * n * sizeof(float);
    int returned_results = 0;
    void* staged_result = nullptr;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    ml_backend_status status = ml_cuda_select(backend);
    ml_backend_status cleanup_status = ML_BACKEND_STATUS_OK;
    cublasStatus_t library_status;
    cublasStatus_t destroy_status;
    ml_cuda_context* context = static_cast<ml_cuda_context*>(backend->_context);

    std::memset(&heuristic, 0, sizeof(heuristic));
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_runtime_status(cudaMalloc(&staged_result, result_bytes));
    if (status != ML_BACKEND_STATUS_OK) return status;

    library_status = cublasLtCreate(&handle);
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatmulDescCreate(
            &operation, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatrixLayoutCreate(
            &a_layout, CUDA_R_32F, m, k, k);
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatrixLayoutCreate(
            &b_layout, CUDA_R_32F, k, n, n);
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatrixLayoutCreate(
            &c_layout, CUDA_R_32F, m, n, n);
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatrixLayoutSetAttribute(
            a_layout,
            CUBLASLT_MATRIX_LAYOUT_ORDER,
            &order,
            sizeof(order));
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatrixLayoutSetAttribute(
            b_layout,
            CUBLASLT_MATRIX_LAYOUT_ORDER,
            &order,
            sizeof(order));
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatrixLayoutSetAttribute(
            c_layout,
            CUBLASLT_MATRIX_LAYOUT_ORDER,
            &order,
            sizeof(order));
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatmulPreferenceCreate(&preference);
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatmulPreferenceSetAttribute(
            preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_bytes,
            sizeof(workspace_bytes));
    if (library_status == CUBLAS_STATUS_SUCCESS &&
        context != nullptr && context->fail_next_gemm != 0) {
        context->fail_next_gemm = 0;
        library_status = CUBLAS_STATUS_EXECUTION_FAILED;
    }
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatmulAlgoGetHeuristic(handle,
                                                        operation,
                                                        a_layout,
                                                        b_layout,
                                                        c_layout,
                                                        c_layout,
                                                        preference,
                                                        1,
                                                        &heuristic,
                                                        &returned_results);
    if (library_status == CUBLAS_STATUS_SUCCESS && returned_results != 1)
        library_status = CUBLAS_STATUS_NOT_SUPPORTED;
    if (library_status == CUBLAS_STATUS_SUCCESS)
        library_status = cublasLtMatmul(handle,
                                        operation,
                                        &alpha,
                                        a,
                                        a_layout,
                                        b,
                                        b_layout,
                                        &beta,
                                        staged_result,
                                        c_layout,
                                        staged_result,
                                        c_layout,
                                        &heuristic.algo,
                                        nullptr,
                                        0u,
                                        nullptr);
    status = ml_cublas_status(library_status);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_sync_status(cudaDeviceSynchronize());

    if (preference != nullptr) {
        destroy_status = cublasLtMatmulPreferenceDestroy(preference);
        if (cleanup_status == ML_BACKEND_STATUS_OK)
            cleanup_status = ml_cublas_status(destroy_status);
    }
    if (c_layout != nullptr) {
        destroy_status = cublasLtMatrixLayoutDestroy(c_layout);
        if (cleanup_status == ML_BACKEND_STATUS_OK)
            cleanup_status = ml_cublas_status(destroy_status);
    }
    if (b_layout != nullptr) {
        destroy_status = cublasLtMatrixLayoutDestroy(b_layout);
        if (cleanup_status == ML_BACKEND_STATUS_OK)
            cleanup_status = ml_cublas_status(destroy_status);
    }
    if (a_layout != nullptr) {
        destroy_status = cublasLtMatrixLayoutDestroy(a_layout);
        if (cleanup_status == ML_BACKEND_STATUS_OK)
            cleanup_status = ml_cublas_status(destroy_status);
    }
    if (operation != nullptr) {
        destroy_status = cublasLtMatmulDescDestroy(operation);
        if (cleanup_status == ML_BACKEND_STATUS_OK)
            cleanup_status = ml_cublas_status(destroy_status);
    }
    if (handle != nullptr) {
        destroy_status = cublasLtDestroy(handle);
        if (cleanup_status == ML_BACKEND_STATUS_OK)
            cleanup_status = ml_cublas_status(destroy_status);
    }
    if (status == ML_BACKEND_STATUS_OK) status = cleanup_status;
    if (status == ML_BACKEND_STATUS_OK) {
        status = ml_cuda_runtime_status(cudaFree(c->_handle));
        if (status == ML_BACKEND_STATUS_OK) {
            c->_handle = staged_result;
            staged_result = nullptr;
        }
    }
    if (staged_result != nullptr) {
        cudaError_t free_status = cudaFree(staged_result);
        if (status == ML_BACKEND_STATUS_OK)
            status = ml_cuda_runtime_status(free_status);
    }
    return status;
}

static void ml_cuda_destroy(ml_backend* backend) {
    std::free(backend->_context);
    backend->_context = nullptr;
}

static const ml_backend_operations g_cuda_operations = {
    ml_cuda_allocate,
    ml_cuda_release,
    ml_cuda_copy_to_device,
    ml_cuda_copy_to_host,
    ml_cuda_synchronize,
    ml_cuda_gemm_f32,
    ml_cuda_destroy
};

static ml_backend_status ml_cuda_query_device(
    int device_index,
    ml_backend_device_info* out_info) {
    cudaDeviceProp properties;
    ml_backend_device_info staged;
    int count = 0;
    cudaError_t runtime_status = cudaGetDeviceCount(&count);
    if (runtime_status != cudaSuccess)
        return ml_cuda_runtime_status(runtime_status);
    if (device_index < 0 || device_index >= count)
        return ML_BACKEND_STATUS_INVALID_DEVICE;
    runtime_status = cudaGetDeviceProperties(&properties, device_index);
    if (runtime_status != cudaSuccess)
        return ml_cuda_runtime_status(runtime_status);
    std::memset(&staged, 0, sizeof(staged));
    staged.kind = ML_BACKEND_KIND_CUDA;
    staged.device_index = device_index;
    staged.total_memory_bytes = properties.totalGlobalMem;
    staged.compute_capability_major = properties.major;
    staged.compute_capability_minor = properties.minor;
    staged.precision_flags = ML_BACKEND_PRECISION_FP32;
    if (properties.major > 5 ||
        (properties.major == 5 && properties.minor >= 3))
        staged.precision_flags |= ML_BACKEND_PRECISION_FP16;
    if (properties.major >= 8)
        staged.precision_flags |= ML_BACKEND_PRECISION_BF16;
    (void)std::snprintf(staged.name, sizeof(staged.name), "%s", properties.name);
    *out_info = staged;
    return ML_BACKEND_STATUS_OK;
}

extern "C" ml_backend_status ml_backend_cuda_device_count(size_t* out_count) {
    int count = 0;
    cudaError_t status;
    if (out_count == nullptr) return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice) {
        *out_count = 0u;
        return ML_BACKEND_STATUS_OK;
    }
    if (status != cudaSuccess) return ml_cuda_runtime_status(status);
    *out_count = static_cast<size_t>(count);
    return ML_BACKEND_STATUS_OK;
}

extern "C" ml_backend_status ml_backend_cuda_device_info(
    int device_index,
    ml_backend_device_info* out_info) {
    ml_backend_device_info staged;
    ml_backend_status status;
    if (out_info == nullptr || device_index < 0)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    status = ml_cuda_query_device(device_index, &staged);
    if (status == ML_BACKEND_STATUS_OK) *out_info = staged;
    return status;
}

extern "C" ml_backend_status ml_backend_cuda_init(
    ml_backend* staged_backend,
    int device_index) {
    ml_backend_device_info info;
    ml_backend staged;
    ml_backend_status status;
    ml_cuda_context* context;
    if (staged_backend == nullptr || device_index < 0)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    status = ml_cuda_query_device(device_index, &info);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_runtime_status(cudaSetDevice(device_index));
    if (status != ML_BACKEND_STATUS_OK) return status;
    context = static_cast<ml_cuda_context*>(
        std::calloc(1u, sizeof(ml_cuda_context)));
    if (context == nullptr) return ML_BACKEND_STATUS_OUT_OF_MEMORY;
    ml_backend_empty(&staged);
    staged._operations = &g_cuda_operations;
    staged._context = context;
    staged._magic = ML_BACKEND_MAGIC;
    staged._device_index = device_index;
    staged._kind = static_cast<int>(ML_BACKEND_KIND_CUDA);
    staged._precision_flags = info.precision_flags;
    staged._total_memory_bytes = info.total_memory_bytes;
    staged._compute_capability_major = info.compute_capability_major;
    staged._compute_capability_minor = info.compute_capability_minor;
    staged._mock_fail_operation = ML_BACKEND_NO_MOCK_FAULT;
    (void)std::snprintf(staged._name, sizeof(staged._name), "%s", info.name);
    *staged_backend = staged;
    return ML_BACKEND_STATUS_OK;
}

extern "C" ml_backend_status ml_backend_cuda_test_fail_next_gemm(
    ml_backend* backend) {
    ml_cuda_context* context;
    if (backend == nullptr || !ml_backend_is_valid(backend) ||
        backend->_kind != static_cast<int>(ML_BACKEND_KIND_CUDA))
        return ML_BACKEND_STATUS_INVALID_STATE;
    context = static_cast<ml_cuda_context*>(backend->_context);
    if (context == nullptr) return ML_BACKEND_STATUS_INVALID_STATE;
    context->fail_next_gemm = 1;
    return ML_BACKEND_STATUS_OK;
}
