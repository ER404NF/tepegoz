#include "ml_backend.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ml_backend_internal.h"
#include "top_tensor.h"

static int ml_backend_kind_is_valid(ml_backend_kind kind) {
    return kind == ML_BACKEND_KIND_CPU || kind == ML_BACKEND_KIND_CUDA ||
           kind == ML_BACKEND_KIND_MOCK;
}

static int ml_backend_precision_is_valid(ml_backend_precision precision) {
    return precision == ML_BACKEND_PRECISION_FP32 ||
           precision == ML_BACKEND_PRECISION_FP16 ||
           precision == ML_BACKEND_PRECISION_BF16;
}

static int ml_backend_mock_operation_is_valid(
    ml_backend_mock_operation operation) {
    return operation >= ML_BACKEND_MOCK_FAIL_ALLOCATION &&
           operation <= ML_BACKEND_MOCK_FAIL_LAYERNORM_BACKWARD;
}

const char* ml_backend_status_to_string(ml_backend_status status) {
    switch (status) {
        case ML_BACKEND_STATUS_OK: return "TEPEGOZ_BACKEND_OK";
        case ML_BACKEND_STATUS_ERROR: return "TEPEGOZ_BACKEND_ERROR";
        case ML_BACKEND_STATUS_INVALID_ARGUMENT:
            return "TEPEGOZ_BACKEND_INVALID_ARGUMENT";
        case ML_BACKEND_STATUS_INVALID_STATE:
            return "TEPEGOZ_BACKEND_INVALID_STATE";
        case ML_BACKEND_STATUS_UNAVAILABLE:
            return "TEPEGOZ_BACKEND_UNAVAILABLE";
        case ML_BACKEND_STATUS_OUT_OF_MEMORY:
            return "TEPEGOZ_BACKEND_OUT_OF_MEMORY";
        case ML_BACKEND_STATUS_OVERFLOW: return "TEPEGOZ_BACKEND_OVERFLOW";
        case ML_BACKEND_STATUS_INVALID_DEVICE:
            return "TEPEGOZ_BACKEND_INVALID_DEVICE";
        case ML_BACKEND_STATUS_COPY_FAILED:
            return "TEPEGOZ_BACKEND_COPY_FAILED";
        case ML_BACKEND_STATUS_SYNCHRONIZATION_FAILED:
            return "TEPEGOZ_BACKEND_SYNCHRONIZATION_FAILED";
        case ML_BACKEND_STATUS_DEVICE_ERROR:
            return "TEPEGOZ_BACKEND_DEVICE_ERROR";
        default: return "TEPEGOZ_BACKEND_UNKNOWN";
    }
}

ml_status ml_backend_status_to_ml_status(ml_backend_status status) {
    switch (status) {
        case ML_BACKEND_STATUS_OK: return ML_STATUS_OK;
        case ML_BACKEND_STATUS_INVALID_ARGUMENT:
        case ML_BACKEND_STATUS_INVALID_DEVICE:
            return ML_STATUS_INVALID_ARGUMENT;
        case ML_BACKEND_STATUS_INVALID_STATE:
        case ML_BACKEND_STATUS_UNAVAILABLE:
            return ML_STATUS_INVALID_STATE;
        case ML_BACKEND_STATUS_ERROR:
        case ML_BACKEND_STATUS_OUT_OF_MEMORY:
        case ML_BACKEND_STATUS_OVERFLOW:
        case ML_BACKEND_STATUS_COPY_FAILED:
        case ML_BACKEND_STATUS_SYNCHRONIZATION_FAILED:
        case ML_BACKEND_STATUS_DEVICE_ERROR:
        default:
            return ML_STATUS_ERROR;
    }
}

void ml_backend_empty(ml_backend* backend) {
    if (backend != NULL) memset(backend, 0, sizeof(*backend));
}

int ml_backend_is_empty(const ml_backend* backend) {
    const unsigned char* bytes;
    size_t index;
    if (backend == NULL) return 0;
    bytes = (const unsigned char*)backend;
    for (index = 0u; index < sizeof(*backend); ++index) {
        if (bytes[index] != 0u) return 0;
    }
    return 1;
}

int ml_backend_is_valid(const ml_backend* backend) {
    return backend != NULL && backend->_magic == ML_BACKEND_MAGIC &&
           backend->_operations != NULL && backend->_device_index >= 0 &&
           ml_backend_kind_is_valid((ml_backend_kind)backend->_kind) &&
           backend->_name[0] != '\0';
}

static int ml_backend_mock_should_fail(ml_backend* backend,
                                       ml_backend_mock_operation operation) {
    size_t* counter;
    if (backend == NULL || backend->_kind != (int)ML_BACKEND_KIND_MOCK ||
        backend->_mock_fail_operation != (int)operation) return 0;
    counter = &backend->_mock_operation_counts[(int)operation];
    *counter += 1u;
    return *counter == backend->_mock_fail_occurrence;
}

static ml_backend_status ml_host_allocate(ml_backend* backend,
                                          size_t size_bytes,
                                          void** out_handle) {
    void* allocation;
    if (out_handle == NULL) return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (ml_backend_mock_should_fail(backend,
                                    ML_BACKEND_MOCK_FAIL_ALLOCATION))
        return ML_BACKEND_STATUS_OUT_OF_MEMORY;
    allocation = malloc(size_bytes);
    if (allocation == NULL) return ML_BACKEND_STATUS_OUT_OF_MEMORY;
    *out_handle = allocation;
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_release(ml_backend* backend, void* handle) {
    (void)backend;
    free(handle);
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_copy_to_device(ml_backend* backend,
                                                 void* destination,
                                                 size_t destination_offset,
                                                 const void* source,
                                                 size_t size_bytes) {
    if (ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_HOST_TO_DEVICE))
        return ML_BACKEND_STATUS_COPY_FAILED;
    memcpy((unsigned char*)destination + destination_offset,
           source,
           size_bytes);
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_copy_to_host(ml_backend* backend,
                                               void* destination,
                                               const void* source,
                                               size_t source_offset,
                                               size_t size_bytes) {
    if (ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_DEVICE_TO_HOST))
        return ML_BACKEND_STATUS_COPY_FAILED;
    memcpy(destination,
           (const unsigned char*)source + source_offset,
           size_bytes);
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_synchronize(ml_backend* backend) {
    if (ml_backend_mock_should_fail(backend,
                                    ML_BACKEND_MOCK_FAIL_SYNCHRONIZE))
        return ML_BACKEND_STATUS_SYNCHRONIZATION_FAILED;
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_gemm_f32(ml_backend* backend,
                                           const void* a_handle,
                                           const void* b_handle,
                                           ml_device_buffer* c_buffer,
                                           size_t m,
                                           size_t n,
                                           size_t k) {
    const float* a = (const float*)a_handle;
    const float* b = (const float*)b_handle;
    float* c = (float*)c_buffer->_handle;
    size_t row;
    size_t column;
    size_t inner;
    if (ml_backend_mock_should_fail(backend, ML_BACKEND_MOCK_FAIL_GEMM))
        return ML_BACKEND_STATUS_DEVICE_ERROR;
    for (row = 0u; row < m; ++row) {
        for (column = 0u; column < n; ++column) {
            float sum = 0.0f;
            for (inner = 0u; inner < k; ++inner)
                sum += a[row * k + inner] * b[inner * n + column];
            c[row * n + column] = sum;
        }
    }
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_model_status(ml_status status) {
    switch (status) {
        case ML_STATUS_OK: return ML_BACKEND_STATUS_OK;
        case ML_STATUS_INVALID_ARGUMENT:
            return ML_BACKEND_STATUS_INVALID_ARGUMENT;
        case ML_STATUS_INVALID_STATE:
            return ML_BACKEND_STATUS_INVALID_STATE;
        case ML_STATUS_ERROR:
        default:
            return ML_BACKEND_STATUS_OUT_OF_MEMORY;
    }
}

static ml_backend_status ml_host_embedding_lookup_f32(
    ml_backend* backend,
    const void* table_handle,
    const void* indices_handle,
    ml_device_buffer* out,
    size_t table_rows,
    size_t width,
    size_t index_count) {
    void* staged = NULL;
    const size_t out_bytes = index_count * width * sizeof(float);
    mat_t table = {(float*)table_handle, (int)table_rows, (int)width};
    mat_t staged_out = {NULL, (int)index_count, (int)width};
    ml_backend_status status;
    if (ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_EMBEDDING_LOOKUP))
        return ML_BACKEND_STATUS_DEVICE_ERROR;
    status = ml_host_allocate(backend, out_bytes, &staged);
    if (status != ML_BACKEND_STATUS_OK) return status;
    staged_out.data = (float*)staged;
    status = ml_host_model_status(mat_embedding_lookup(
        staged_out,
        table,
        (const uint8_t*)indices_handle,
        index_count));
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(out->_handle, staged, out_bytes);
    free(staged);
    return status;
}

static ml_backend_status ml_host_embedding_backward_f32(
    ml_backend* backend,
    ml_device_buffer* d_table,
    const void* indices_handle,
    const void* d_out_handle,
    size_t table_rows,
    size_t width,
    size_t index_count) {
    void* staged = NULL;
    const size_t table_bytes = table_rows * width * sizeof(float);
    mat_t staged_table = {NULL, (int)table_rows, (int)width};
    mat_t d_out = {(float*)d_out_handle, (int)index_count, (int)width};
    ml_backend_status status;
    if (ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_EMBEDDING_BACKWARD))
        return ML_BACKEND_STATUS_DEVICE_ERROR;
    status = ml_host_allocate(backend, table_bytes, &staged);
    if (status != ML_BACKEND_STATUS_OK) return status;
    memcpy(staged, d_table->_handle, table_bytes);
    staged_table.data = (float*)staged;
    status = ml_host_model_status(mat_embedding_backward(
        staged_table,
        (const uint8_t*)indices_handle,
        index_count,
        d_out));
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(d_table->_handle, staged, table_bytes);
    free(staged);
    return status;
}

static ml_backend_status ml_host_layernorm_f32(
    ml_backend* backend,
    const void* x_handle,
    const void* gamma_handle,
    const void* beta_handle,
    ml_device_buffer* out,
    size_t rows,
    size_t columns,
    float epsilon) {
    void* staged = NULL;
    const size_t matrix_bytes = rows * columns * sizeof(float);
    mat_t x = {(float*)x_handle, (int)rows, (int)columns};
    mat_t staged_out = {NULL, (int)rows, (int)columns};
    ml_backend_status status;
    if (ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_LAYERNORM_FORWARD))
        return ML_BACKEND_STATUS_DEVICE_ERROR;
    status = ml_host_allocate(backend, matrix_bytes, &staged);
    if (status != ML_BACKEND_STATUS_OK) return status;
    staged_out.data = (float*)staged;
    status = ml_host_model_status(mat_layernorm_rowwise(
        staged_out,
        x,
        (const float*)gamma_handle,
        (const float*)beta_handle,
        epsilon));
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(out->_handle, staged, matrix_bytes);
    free(staged);
    return status;
}

static ml_backend_status ml_host_layernorm_backward_f32(
    ml_backend* backend,
    const void* x_handle,
    const void* gamma_handle,
    const void* dy_handle,
    ml_device_buffer* packed_out,
    size_t rows,
    size_t columns,
    float epsilon) {
    void* staged = NULL;
    size_t dgamma_offset;
    size_t dbeta_offset;
    size_t total_bytes;
    mat_t x = {(float*)x_handle, (int)rows, (int)columns};
    mat_t dy = {(float*)dy_handle, (int)rows, (int)columns};
    mat_t dx = {NULL, (int)rows, (int)columns};
    ml_backend_status status;
    if (ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_LAYERNORM_BACKWARD))
        return ML_BACKEND_STATUS_DEVICE_ERROR;
    status = ml_backend_layernorm_backward_layout(rows,
                                                   columns,
                                                   &dgamma_offset,
                                                   &dbeta_offset,
                                                   &total_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_host_allocate(backend, total_bytes, &staged);
    if (status != ML_BACKEND_STATUS_OK) return status;
    dx.data = (float*)staged;
    status = ml_host_model_status(mat_layernorm_rowwise_backward(
        dx,
        (float*)((unsigned char*)staged + dgamma_offset),
        (float*)((unsigned char*)staged + dbeta_offset),
        x,
        (const float*)gamma_handle,
        dy,
        epsilon));
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(packed_out->_handle, staged, total_bytes);
    free(staged);
    return status;
}

static void ml_host_destroy(ml_backend* backend) {
    (void)backend;
}

static const ml_backend_operations g_host_operations = {
    ml_host_allocate,
    ml_host_release,
    ml_host_copy_to_device,
    ml_host_copy_to_host,
    ml_host_synchronize,
    ml_host_gemm_f32,
    ml_host_embedding_lookup_f32,
    ml_host_embedding_backward_f32,
    ml_host_layernorm_f32,
    ml_host_layernorm_backward_f32,
    ml_host_destroy
};

static void ml_backend_stage_host(ml_backend* backend,
                                  ml_backend_kind kind,
                                  const char* name) {
    ml_backend_empty(backend);
    backend->_operations = &g_host_operations;
    backend->_magic = ML_BACKEND_MAGIC;
    backend->_device_index = 0;
    backend->_kind = (int)kind;
    backend->_precision_flags = ML_BACKEND_PRECISION_FP32;
    backend->_mock_fail_operation = ML_BACKEND_NO_MOCK_FAULT;
    (void)snprintf(backend->_name, sizeof(backend->_name), "%s", name);
}

ml_backend_status ml_backend_init(ml_backend* backend,
                                  ml_backend_kind kind,
                                  int device_index) {
    ml_backend staged;
    ml_backend_status status;
    if (backend == NULL || !ml_backend_kind_is_valid(kind) || device_index < 0)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_empty(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    if (kind == ML_BACKEND_KIND_CPU) {
        if (device_index != 0) return ML_BACKEND_STATUS_INVALID_DEVICE;
        ml_backend_stage_host(&staged,
                              ML_BACKEND_KIND_CPU,
                              "TEPEGOZ C11 CPU reference");
    } else if (kind == ML_BACKEND_KIND_MOCK) {
        if (device_index != 0) return ML_BACKEND_STATUS_INVALID_DEVICE;
        ml_backend_stage_host(&staged,
                              ML_BACKEND_KIND_MOCK,
                              "TEPEGOZ deterministic mock device");
    } else {
        ml_backend_empty(&staged);
        status = ml_backend_cuda_init(&staged, device_index);
        if (status != ML_BACKEND_STATUS_OK) return status;
        if (!ml_backend_is_valid(&staged)) {
            if (staged._operations != NULL) {
                const ml_backend_operations* operations =
                    (const ml_backend_operations*)staged._operations;
                if (operations->destroy != NULL) operations->destroy(&staged);
            }
            return ML_BACKEND_STATUS_ERROR;
        }
    }
    *backend = staged;
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_backend_free(ml_backend* backend) {
    const ml_backend_operations* operations;
    if (backend == NULL) return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (ml_backend_is_empty(backend)) return ML_BACKEND_STATUS_OK;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    if (backend->_live_allocations != 0u)
        return ML_BACKEND_STATUS_INVALID_STATE;
    operations = (const ml_backend_operations*)backend->_operations;
    if (operations->destroy != NULL) operations->destroy(backend);
    ml_backend_empty(backend);
    return ML_BACKEND_STATUS_OK;
}

static void ml_backend_host_device_info(ml_backend_kind kind,
                                        ml_backend_device_info* info) {
    memset(info, 0, sizeof(*info));
    info->kind = kind;
    info->device_index = 0;
    info->precision_flags = ML_BACKEND_PRECISION_FP32;
    (void)snprintf(info->name,
                   sizeof(info->name),
                   "%s",
                   kind == ML_BACKEND_KIND_CPU
                       ? "TEPEGOZ C11 CPU reference"
                       : "TEPEGOZ deterministic mock device");
}

ml_backend_status ml_backend_device_count(ml_backend_kind kind,
                                          size_t* out_count) {
    size_t staged_count;
    ml_backend_status status;
    if (out_count == NULL || !ml_backend_kind_is_valid(kind))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (kind == ML_BACKEND_KIND_CPU || kind == ML_BACKEND_KIND_MOCK) {
        *out_count = 1u;
        return ML_BACKEND_STATUS_OK;
    }
    status = ml_backend_cuda_device_count(&staged_count);
    if (status == ML_BACKEND_STATUS_OK) *out_count = staged_count;
    return status;
}

ml_backend_status ml_backend_device_info_at(ml_backend_kind kind,
                                            int device_index,
                                            ml_backend_device_info* out_info) {
    ml_backend_device_info staged;
    ml_backend_status status;
    if (out_info == NULL || !ml_backend_kind_is_valid(kind) ||
        device_index < 0) return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (kind == ML_BACKEND_KIND_CPU || kind == ML_BACKEND_KIND_MOCK) {
        if (device_index != 0) return ML_BACKEND_STATUS_INVALID_DEVICE;
        ml_backend_host_device_info(kind, &staged);
        *out_info = staged;
        return ML_BACKEND_STATUS_OK;
    }
    status = ml_backend_cuda_device_info(device_index, &staged);
    if (status == ML_BACKEND_STATUS_OK) *out_info = staged;
    return status;
}

ml_backend_status ml_backend_identity(const ml_backend* backend,
                                      ml_backend_device_info* out_info) {
    ml_backend_device_info staged;
    if (out_info == NULL) return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    memset(&staged, 0, sizeof(staged));
    staged.kind = (ml_backend_kind)backend->_kind;
    staged.device_index = backend->_device_index;
    staged.total_memory_bytes = backend->_total_memory_bytes;
    staged.compute_capability_major = backend->_compute_capability_major;
    staged.compute_capability_minor = backend->_compute_capability_minor;
    staged.precision_flags = backend->_precision_flags;
    (void)snprintf(staged.name, sizeof(staged.name), "%s", backend->_name);
    *out_info = staged;
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_backend_supports_precision(
    const ml_backend* backend,
    ml_backend_precision precision,
    int* out_supported) {
    int staged;
    if (out_supported == NULL || !ml_backend_precision_is_valid(precision))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    staged = (backend->_precision_flags & (uint32_t)precision) != 0u;
    *out_supported = staged;
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_backend_buffer_size(size_t element_count,
                                         size_t element_size,
                                         size_t* out_size_bytes) {
    size_t staged;
    if (out_size_bytes == NULL || element_size == 0u)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (element_count != 0u && element_size > SIZE_MAX / element_count)
        return ML_BACKEND_STATUS_OVERFLOW;
    staged = element_count * element_size;
    *out_size_bytes = staged;
    return ML_BACKEND_STATUS_OK;
}

void ml_device_buffer_empty(ml_device_buffer* buffer) {
    if (buffer != NULL) memset(buffer, 0, sizeof(*buffer));
}

int ml_device_buffer_is_empty(const ml_device_buffer* buffer) {
    return buffer != NULL && buffer->_handle == NULL &&
           buffer->size_bytes == 0u && buffer->_owner == NULL &&
           buffer->_magic == 0u;
}

int ml_device_buffer_is_valid(const ml_device_buffer* buffer) {
    return buffer != NULL && buffer->_handle != NULL &&
           buffer->size_bytes != 0u && buffer->_owner != NULL &&
           buffer->_magic == ML_DEVICE_BUFFER_MAGIC &&
           ml_backend_is_valid(buffer->_owner);
}

ml_backend_status ml_device_buffer_alloc(ml_backend* backend,
                                         size_t size_bytes,
                                         ml_device_buffer* out_buffer) {
    const ml_backend_operations* operations;
    ml_device_buffer staged;
    ml_backend_status status;
    void* handle = NULL;
    if (out_buffer == NULL || size_bytes == 0u)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    if (!ml_device_buffer_is_empty(out_buffer))
        return ML_BACKEND_STATUS_INVALID_STATE;
    if (backend->_live_allocations == SIZE_MAX)
        return ML_BACKEND_STATUS_OVERFLOW;
    operations = (const ml_backend_operations*)backend->_operations;
    status = operations->allocate(backend, size_bytes, &handle);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (handle == NULL) return ML_BACKEND_STATUS_ERROR;
    ml_device_buffer_empty(&staged);
    staged._handle = handle;
    staged.size_bytes = size_bytes;
    staged._owner = backend;
    staged._magic = ML_DEVICE_BUFFER_MAGIC;
    backend->_live_allocations += 1u;
    *out_buffer = staged;
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_device_buffer_free(ml_backend* backend,
                                        ml_device_buffer* buffer) {
    const ml_backend_operations* operations;
    ml_backend_status status;
    if (backend == NULL || buffer == NULL)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    if (ml_device_buffer_is_empty(buffer)) return ML_BACKEND_STATUS_OK;
    if (!ml_device_buffer_is_valid(buffer) || buffer->_owner != backend ||
        backend->_live_allocations == 0u)
        return ML_BACKEND_STATUS_INVALID_STATE;
    operations = (const ml_backend_operations*)backend->_operations;
    status = operations->release(backend, buffer->_handle);
    if (status != ML_BACKEND_STATUS_OK) return status;
    backend->_live_allocations -= 1u;
    ml_device_buffer_empty(buffer);
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_backend_validate_copy(
    ml_backend* backend,
    const ml_device_buffer* buffer,
    size_t offset,
    size_t size_bytes) {
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    if (!ml_device_buffer_is_valid(buffer) || buffer->_owner != backend)
        return ML_BACKEND_STATUS_INVALID_STATE;
    if (offset > buffer->size_bytes ||
        size_bytes > buffer->size_bytes - offset)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_backend_copy_to_device(
    ml_backend* backend,
    ml_device_buffer* destination,
    size_t destination_offset,
    const void* source,
    size_t size_bytes) {
    const ml_backend_operations* operations;
    ml_backend_status status = ml_backend_validate_copy(
        backend, destination, destination_offset, size_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (size_bytes == 0u) return ML_BACKEND_STATUS_OK;
    if (source == NULL) return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->copy_to_device(backend,
                                      destination->_handle,
                                      destination_offset,
                                      source,
                                      size_bytes);
}

ml_backend_status ml_backend_copy_to_host(
    ml_backend* backend,
    void* destination,
    const ml_device_buffer* source,
    size_t source_offset,
    size_t size_bytes) {
    const ml_backend_operations* operations;
    ml_backend_status status = ml_backend_validate_copy(
        backend, source, source_offset, size_bytes);
    void* staged;
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (size_bytes == 0u) return ML_BACKEND_STATUS_OK;
    if (destination == NULL) return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    staged = malloc(size_bytes);
    if (staged == NULL) return ML_BACKEND_STATUS_OUT_OF_MEMORY;
    operations = (const ml_backend_operations*)backend->_operations;
    status = operations->copy_to_host(backend,
                                      staged,
                                      source->_handle,
                                      source_offset,
                                      size_bytes);
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(destination, staged, size_bytes);
    free(staged);
    return status;
}

ml_backend_status ml_backend_synchronize(ml_backend* backend) {
    const ml_backend_operations* operations;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->synchronize(backend);
}

static ml_backend_status ml_backend_gemm_buffer_size(size_t rows,
                                                      size_t columns,
                                                      size_t* out_size) {
    size_t element_count;
    if (rows > SIZE_MAX / columns) return ML_BACKEND_STATUS_OVERFLOW;
    element_count = rows * columns;
    return ml_backend_buffer_size(element_count, sizeof(float), out_size);
}

ml_backend_status ml_backend_gemm_f32(
    ml_backend* backend,
    const ml_device_buffer* a,
    const ml_device_buffer* b,
    ml_device_buffer* c,
    size_t m,
    size_t n,
    size_t k) {
    const ml_backend_operations* operations;
    size_t a_size;
    size_t b_size;
    size_t c_size;
    ml_backend_status status;
    if (m == 0u || n == 0u || k == 0u)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    if (!ml_device_buffer_is_valid(a) || !ml_device_buffer_is_valid(b) ||
        !ml_device_buffer_is_valid(c) || a->_owner != backend ||
        b->_owner != backend || c->_owner != backend)
        return ML_BACKEND_STATUS_INVALID_STATE;
    if (c->_handle == a->_handle || c->_handle == b->_handle)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    status = ml_backend_gemm_buffer_size(m, k, &a_size);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_gemm_buffer_size(k, n, &b_size);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_gemm_buffer_size(m, n, &c_size);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (a->size_bytes < a_size || b->size_bytes < b_size ||
        c->size_bytes < c_size)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->gemm_f32(backend,
                                a->_handle,
                                b->_handle,
                                c,
                                m,
                                n,
                                k);
}

static ml_backend_status ml_backend_matrix_size(size_t rows,
                                                 size_t columns,
                                                 size_t* out_size) {
    size_t count;
    if (rows == 0u || columns == 0u)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (rows > (size_t)INT_MAX || columns > (size_t)INT_MAX)
        return ML_BACKEND_STATUS_OVERFLOW;
    if (rows > SIZE_MAX / columns) return ML_BACKEND_STATUS_OVERFLOW;
    count = rows * columns;
    return ml_backend_buffer_size(count, sizeof(float), out_size);
}

static ml_backend_status ml_backend_validate_owned_buffer(
    const ml_backend* backend,
    const ml_device_buffer* buffer,
    size_t required_size) {
    if (!ml_device_buffer_is_valid(buffer) || buffer->_owner != backend)
        return ML_BACKEND_STATUS_INVALID_STATE;
    if (buffer->size_bytes < required_size)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_backend_embedding_lookup_f32(
    ml_backend* backend,
    const ml_device_buffer* table,
    const ml_device_buffer* indices,
    ml_device_buffer* out,
    size_t table_rows,
    size_t width,
    size_t index_count) {
    const ml_backend_operations* operations;
    size_t table_bytes;
    size_t out_bytes;
    ml_backend_status status;
    if (table_rows == 0u || table_rows > 256u || index_count == 0u)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_matrix_size(table_rows, width, &table_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_matrix_size(index_count, width, &out_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, table, table_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, indices, index_count);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, out, out_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (out->_handle == table->_handle || out->_handle == indices->_handle)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->embedding_lookup_f32(backend,
                                             table->_handle,
                                             indices->_handle,
                                             out,
                                             table_rows,
                                             width,
                                             index_count);
}

ml_backend_status ml_backend_embedding_backward_f32(
    ml_backend* backend,
    ml_device_buffer* d_table,
    const ml_device_buffer* indices,
    const ml_device_buffer* d_out,
    size_t table_rows,
    size_t width,
    size_t index_count) {
    const ml_backend_operations* operations;
    size_t table_bytes;
    size_t d_out_bytes;
    ml_backend_status status;
    if (table_rows == 0u || table_rows > 256u || index_count == 0u)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_matrix_size(table_rows, width, &table_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_matrix_size(index_count, width, &d_out_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, d_table, table_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, indices, index_count);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, d_out, d_out_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (d_table->_handle == indices->_handle ||
        d_table->_handle == d_out->_handle)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->embedding_backward_f32(backend,
                                               d_table,
                                               indices->_handle,
                                               d_out->_handle,
                                               table_rows,
                                               width,
                                               index_count);
}

ml_backend_status ml_backend_layernorm_f32(
    ml_backend* backend,
    const ml_device_buffer* x,
    const ml_device_buffer* gamma,
    const ml_device_buffer* beta,
    ml_device_buffer* out,
    size_t rows,
    size_t columns,
    float epsilon) {
    const ml_backend_operations* operations;
    size_t matrix_bytes;
    size_t feature_bytes;
    ml_backend_status status;
    if (!isfinite((double)epsilon) || !(epsilon > 0.0f))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_matrix_size(rows, columns, &matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_buffer_size(columns, sizeof(float), &feature_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, x, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, gamma, feature_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, beta, feature_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, out, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (out->_handle == x->_handle || out->_handle == gamma->_handle ||
        out->_handle == beta->_handle)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->layernorm_f32(backend,
                                     x->_handle,
                                     gamma->_handle,
                                     beta->_handle,
                                     out,
                                     rows,
                                     columns,
                                     epsilon);
}

ml_backend_status ml_backend_layernorm_backward_layout(
    size_t rows,
    size_t columns,
    size_t* out_dgamma_offset_bytes,
    size_t* out_dbeta_offset_bytes,
    size_t* out_total_size_bytes) {
    size_t matrix_bytes;
    size_t feature_bytes;
    size_t dgamma_offset;
    size_t dbeta_offset;
    size_t total_bytes;
    ml_backend_status status;
    if (out_dgamma_offset_bytes == NULL || out_dbeta_offset_bytes == NULL ||
        out_total_size_bytes == NULL)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (out_dgamma_offset_bytes == out_dbeta_offset_bytes ||
        out_dgamma_offset_bytes == out_total_size_bytes ||
        out_dbeta_offset_bytes == out_total_size_bytes)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    status = ml_backend_matrix_size(rows, columns, &matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_buffer_size(columns, sizeof(float), &feature_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (matrix_bytes > SIZE_MAX - feature_bytes)
        return ML_BACKEND_STATUS_OVERFLOW;
    dgamma_offset = matrix_bytes;
    dbeta_offset = dgamma_offset + feature_bytes;
    if (dbeta_offset > SIZE_MAX - feature_bytes)
        return ML_BACKEND_STATUS_OVERFLOW;
    total_bytes = dbeta_offset + feature_bytes;
    *out_dgamma_offset_bytes = dgamma_offset;
    *out_dbeta_offset_bytes = dbeta_offset;
    *out_total_size_bytes = total_bytes;
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_backend_layernorm_backward_f32(
    ml_backend* backend,
    const ml_device_buffer* x,
    const ml_device_buffer* gamma,
    const ml_device_buffer* dy,
    ml_device_buffer* packed_out,
    size_t rows,
    size_t columns,
    float epsilon) {
    const ml_backend_operations* operations;
    size_t matrix_bytes;
    size_t feature_bytes;
    size_t dgamma_offset;
    size_t dbeta_offset;
    size_t total_bytes;
    ml_backend_status status;
    if (!isfinite((double)epsilon) || !(epsilon > 0.0f))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_layernorm_backward_layout(rows,
                                                   columns,
                                                   &dgamma_offset,
                                                   &dbeta_offset,
                                                   &total_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    matrix_bytes = dgamma_offset;
    feature_bytes = dbeta_offset - dgamma_offset;
    status = ml_backend_validate_owned_buffer(backend, x, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, gamma, feature_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, dy, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend,
                                               packed_out,
                                               total_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (packed_out->_handle == x->_handle ||
        packed_out->_handle == gamma->_handle ||
        packed_out->_handle == dy->_handle)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->layernorm_backward_f32(backend,
                                              x->_handle,
                                              gamma->_handle,
                                              dy->_handle,
                                              packed_out,
                                              rows,
                                              columns,
                                              epsilon);
}

ml_backend_status ml_backend_mock_set_fault(
    ml_backend* backend,
    ml_backend_mock_operation operation,
    size_t occurrence) {
    if (!ml_backend_is_valid(backend) ||
        backend->_kind != (int)ML_BACKEND_KIND_MOCK)
        return ML_BACKEND_STATUS_INVALID_STATE;
    if (!ml_backend_mock_operation_is_valid(operation) || occurrence == 0u)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    backend->_mock_fail_operation = (int)operation;
    backend->_mock_fail_occurrence = occurrence;
    memset(backend->_mock_operation_counts,
           0,
           sizeof(backend->_mock_operation_counts));
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_backend_mock_reset_faults(ml_backend* backend) {
    if (!ml_backend_is_valid(backend) ||
        backend->_kind != (int)ML_BACKEND_KIND_MOCK)
        return ML_BACKEND_STATUS_INVALID_STATE;
    backend->_mock_fail_operation = ML_BACKEND_NO_MOCK_FAULT;
    backend->_mock_fail_occurrence = 0u;
    memset(backend->_mock_operation_counts,
           0,
           sizeof(backend->_mock_operation_counts));
    return ML_BACKEND_STATUS_OK;
}
