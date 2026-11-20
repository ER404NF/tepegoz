#include "ml_backend.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ml_backend_internal.h"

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
           operation <= ML_BACKEND_MOCK_FAIL_GEMM;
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
