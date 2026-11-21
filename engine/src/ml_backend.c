#include "ml_backend.h"

#include <float.h>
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
           operation <= ML_BACKEND_MOCK_FAIL_BIAS_ADD;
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
    const size_t a_count = m * k;
    const size_t b_count = k * n;
    const size_t c_count = m * n;
    const size_t c_bytes = c_count * sizeof(float);
    float* staged = NULL;
    size_t row;
    size_t column;
    size_t inner;
    ml_backend_status status;
    if (!all_finite_f32(a, a_count) || !all_finite_f32(b, b_count))
        return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_host_allocate(backend, c_bytes, (void**)&staged);
    if (status == ML_BACKEND_STATUS_OK &&
        ml_backend_mock_should_fail(backend, ML_BACKEND_MOCK_FAIL_GEMM))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status != ML_BACKEND_STATUS_OK) {
        free(staged);
        return status;
    }
    for (row = 0u; row < m; ++row) {
        for (column = 0u; column < n; ++column) {
            double sum = 0.0;
            for (inner = 0u; inner < k; ++inner)
                sum += (double)a[row * k + inner] *
                       (double)b[inner * n + column];
            if (!isfinite(sum) || fabs(sum) > (double)FLT_MAX) {
                free(staged);
                return ML_BACKEND_STATUS_INVALID_STATE;
            }
            staged[row * n + column] = (float)sum;
        }
    }
    memcpy(c_buffer->_handle, staged, c_bytes);
    free(staged);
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

static ml_backend_status ml_host_attention_probabilities(
    const float* q,
    const float* k,
    float* probabilities,
    size_t group_count,
    size_t sequence_length,
    size_t head_dim) {
    const double scale = 1.0 / sqrt((double)head_dim);
    size_t group;
    size_t query;
    size_t key;
    size_t channel;
    for (group = 0u; group < group_count; ++group) {
        const size_t group_base = group * sequence_length;
        for (query = 0u; query < sequence_length; ++query) {
            const size_t query_row = group_base + query;
            float* row = probabilities + query_row * sequence_length;
            double maximum = -INFINITY;
            double denominator = 0.0;
            for (key = 0u; key <= query; ++key) {
                const size_t key_row = group_base + key;
                double dot = 0.0;
                double score;
                for (channel = 0u; channel < head_dim; ++channel) {
                    dot += (double)q[query_row * head_dim + channel] *
                           (double)k[key_row * head_dim + channel];
                }
                score = dot * scale;
                if (!isfinite(score) || fabs(score) > (double)FLT_MAX)
                    return ML_BACKEND_STATUS_INVALID_STATE;
                row[key] = (float)score;
                if (score > maximum) maximum = score;
            }
            for (key = 0u; key <= query; ++key) {
                const double value = exp((double)row[key] - maximum);
                if (!isfinite(value))
                    return ML_BACKEND_STATUS_INVALID_STATE;
                row[key] = (float)value;
                denominator += value;
            }
            if (!(denominator > 0.0) || !isfinite(denominator))
                return ML_BACKEND_STATUS_INVALID_STATE;
            for (key = 0u; key <= query; ++key)
                row[key] = (float)((double)row[key] / denominator);
            for (key = query + 1u; key < sequence_length; ++key)
                row[key] = 0.0f;
        }
    }
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_attention_forward_compute(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* probabilities,
    size_t group_count,
    size_t sequence_length,
    size_t head_dim) {
    size_t group;
    size_t query;
    size_t key;
    size_t channel;
    ml_backend_status status = ml_host_attention_probabilities(
        q, k, probabilities, group_count, sequence_length, head_dim);
    if (status != ML_BACKEND_STATUS_OK) return status;
    for (group = 0u; group < group_count; ++group) {
        const size_t group_base = group * sequence_length;
        for (query = 0u; query < sequence_length; ++query) {
            const size_t query_row = group_base + query;
            const float* row = probabilities + query_row * sequence_length;
            for (channel = 0u; channel < head_dim; ++channel) {
                double result = 0.0;
                for (key = 0u; key <= query; ++key) {
                    result += (double)row[key] *
                              (double)v[(group_base + key) * head_dim + channel];
                }
                if (!isfinite(result) || fabs(result) > (double)FLT_MAX)
                    return ML_BACKEND_STATUS_INVALID_STATE;
                out[query_row * head_dim + channel] = (float)result;
            }
        }
    }
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_causal_attention_f32(
    ml_backend* backend,
    const void* q_handle,
    const void* k_handle,
    const void* v_handle,
    ml_device_buffer* out,
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads) {
    const size_t head_dim = d_model / n_heads;
    const size_t group_count = batch_size * n_heads;
    const size_t value_count = group_count * sequence_length * head_dim;
    const size_t probability_count =
        group_count * sequence_length * sequence_length;
    const size_t value_bytes = value_count * sizeof(float);
    const size_t probability_bytes = probability_count * sizeof(float);
    void* staged = NULL;
    void* probability_storage = NULL;
    ml_backend_status status;
    if (!all_finite_f32((const float*)q_handle, value_count) ||
        !all_finite_f32((const float*)k_handle, value_count) ||
        !all_finite_f32((const float*)v_handle, value_count))
        return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_host_allocate(backend, value_bytes, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_host_allocate(backend,
                                  probability_bytes,
                                  &probability_storage);
    if (status == ML_BACKEND_STATUS_OK && ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_ATTENTION_FORWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        status = ml_host_attention_forward_compute(
            (const float*)q_handle,
            (const float*)k_handle,
            (const float*)v_handle,
            (float*)staged,
            (float*)probability_storage,
            group_count,
            sequence_length,
            head_dim);
    }
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(out->_handle, staged, value_bytes);
    free(probability_storage);
    free(staged);
    return status;
}

static ml_backend_status ml_host_attention_backward_compute(
    const float* q,
    const float* k,
    const float* v,
    const float* d_out,
    float* d_q,
    float* d_k,
    float* d_v,
    float* probabilities,
    float* d_scores,
    size_t group_count,
    size_t sequence_length,
    size_t head_dim) {
    const double scale = 1.0 / sqrt((double)head_dim);
    size_t group;
    size_t query;
    size_t key;
    size_t channel;
    ml_backend_status status = ml_host_attention_probabilities(
        q, k, probabilities, group_count, sequence_length, head_dim);
    if (status != ML_BACKEND_STATUS_OK) return status;
    for (group = 0u; group < group_count; ++group) {
        const size_t group_base = group * sequence_length;
        for (query = 0u; query < sequence_length; ++query) {
            const size_t query_row = group_base + query;
            const float* probability_row =
                probabilities + query_row * sequence_length;
            float* score_row = d_scores + query_row * sequence_length;
            double softmax_dot = 0.0;
            for (key = 0u; key <= query; ++key) {
                const size_t key_row = group_base + key;
                double d_attention = 0.0;
                for (channel = 0u; channel < head_dim; ++channel) {
                    d_attention +=
                        (double)d_out[query_row * head_dim + channel] *
                        (double)v[key_row * head_dim + channel];
                }
                if (!isfinite(d_attention) ||
                    fabs(d_attention) > (double)FLT_MAX)
                    return ML_BACKEND_STATUS_INVALID_STATE;
                score_row[key] = (float)d_attention;
                softmax_dot += (double)probability_row[key] * d_attention;
            }
            if (!isfinite(softmax_dot))
                return ML_BACKEND_STATUS_INVALID_STATE;
            for (key = 0u; key <= query; ++key) {
                const double score = (double)probability_row[key] *
                                     ((double)score_row[key] - softmax_dot) *
                                     scale;
                if (!isfinite(score) || fabs(score) > (double)FLT_MAX)
                    return ML_BACKEND_STATUS_INVALID_STATE;
                score_row[key] = (float)score;
            }
            for (key = query + 1u; key < sequence_length; ++key)
                score_row[key] = 0.0f;
        }
        for (query = 0u; query < sequence_length; ++query) {
            const size_t query_row = group_base + query;
            for (channel = 0u; channel < head_dim; ++channel) {
                double sum = 0.0;
                for (key = 0u; key <= query; ++key) {
                    sum += (double)d_scores[query_row * sequence_length + key] *
                           (double)k[(group_base + key) * head_dim + channel];
                }
                if (!isfinite(sum) || fabs(sum) > (double)FLT_MAX)
                    return ML_BACKEND_STATUS_INVALID_STATE;
                d_q[query_row * head_dim + channel] = (float)sum;
            }
        }
        for (key = 0u; key < sequence_length; ++key) {
            const size_t key_row = group_base + key;
            for (channel = 0u; channel < head_dim; ++channel) {
                double key_sum = 0.0;
                double value_sum = 0.0;
                for (query = key; query < sequence_length; ++query) {
                    const size_t query_row = group_base + query;
                    key_sum +=
                        (double)d_scores[query_row * sequence_length + key] *
                        (double)q[query_row * head_dim + channel];
                    value_sum +=
                        (double)probabilities[query_row * sequence_length + key] *
                        (double)d_out[query_row * head_dim + channel];
                }
                if (!isfinite(key_sum) || fabs(key_sum) > (double)FLT_MAX ||
                    !isfinite(value_sum) ||
                    fabs(value_sum) > (double)FLT_MAX)
                    return ML_BACKEND_STATUS_INVALID_STATE;
                d_k[key_row * head_dim + channel] = (float)key_sum;
                d_v[key_row * head_dim + channel] = (float)value_sum;
            }
        }
    }
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_host_causal_attention_backward_f32(
    ml_backend* backend,
    const void* q_handle,
    const void* k_handle,
    const void* v_handle,
    const void* d_out_handle,
    ml_device_buffer* packed_out,
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads) {
    const size_t head_dim = d_model / n_heads;
    const size_t group_count = batch_size * n_heads;
    const size_t value_count = group_count * sequence_length * head_dim;
    const size_t probability_count =
        group_count * sequence_length * sequence_length;
    const size_t value_bytes = value_count * sizeof(float);
    const size_t total_bytes = value_bytes * 3u;
    const size_t scratch_bytes = probability_count * sizeof(float);
    void* staged = NULL;
    void* probabilities = NULL;
    void* d_scores = NULL;
    ml_backend_status status;
    if (!all_finite_f32((const float*)q_handle, value_count) ||
        !all_finite_f32((const float*)k_handle, value_count) ||
        !all_finite_f32((const float*)v_handle, value_count) ||
        !all_finite_f32((const float*)d_out_handle, value_count))
        return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_host_allocate(backend, total_bytes, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_host_allocate(backend, scratch_bytes, &probabilities);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_host_allocate(backend, scratch_bytes, &d_scores);
    if (status == ML_BACKEND_STATUS_OK && ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_ATTENTION_BACKWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        status = ml_host_attention_backward_compute(
            (const float*)q_handle,
            (const float*)k_handle,
            (const float*)v_handle,
            (const float*)d_out_handle,
            (float*)staged,
            (float*)((unsigned char*)staged + value_bytes),
            (float*)((unsigned char*)staged + value_bytes * 2u),
            (float*)probabilities,
            (float*)d_scores,
            group_count,
            sequence_length,
            head_dim);
    }
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(packed_out->_handle, staged, total_bytes);
    free(d_scores);
    free(probabilities);
    free(staged);
    return status;
}

static ml_backend_status ml_host_residual_add_f32(
    ml_backend* backend,
    const void* left_handle,
    const void* right_handle,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const size_t count = rows * columns;
    const size_t size_bytes = count * sizeof(float);
    const float* left = (const float*)left_handle;
    const float* right = (const float*)right_handle;
    float* staged = NULL;
    size_t index;
    ml_backend_status status;
    if (!all_finite_f32(left, count) || !all_finite_f32(right, count))
        return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_host_allocate(backend, size_bytes, (void**)&staged);
    if (status == ML_BACKEND_STATUS_OK && ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_RESIDUAL_ADD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        for (index = 0u; index < count; ++index) {
            const double value = (double)left[index] + (double)right[index];
            if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
                status = ML_BACKEND_STATUS_INVALID_STATE;
                break;
            }
            staged[index] = (float)value;
        }
    }
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(out->_handle, staged, size_bytes);
    free(staged);
    return status;
}

static ml_backend_status ml_host_relu_f32(
    ml_backend* backend,
    const void* input_handle,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const size_t count = rows * columns;
    const size_t size_bytes = count * sizeof(float);
    const float* input = (const float*)input_handle;
    float* staged = NULL;
    size_t index;
    ml_backend_status status;
    if (!all_finite_f32(input, count))
        return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_host_allocate(backend, size_bytes, (void**)&staged);
    if (status == ML_BACKEND_STATUS_OK && ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_RELU_FORWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        for (index = 0u; index < count; ++index)
            staged[index] = input[index] > 0.0f ? input[index] : 0.0f;
        memcpy(out->_handle, staged, size_bytes);
    }
    free(staged);
    return status;
}

static ml_backend_status ml_host_relu_backward_f32(
    ml_backend* backend,
    const void* pre_activation_handle,
    const void* d_out_handle,
    ml_device_buffer* d_input,
    size_t rows,
    size_t columns) {
    const size_t count = rows * columns;
    const size_t size_bytes = count * sizeof(float);
    const float* pre_activation = (const float*)pre_activation_handle;
    const float* d_out = (const float*)d_out_handle;
    float* staged = NULL;
    size_t index;
    ml_backend_status status;
    if (!all_finite_f32(pre_activation, count) ||
        !all_finite_f32(d_out, count))
        return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_host_allocate(backend, size_bytes, (void**)&staged);
    if (status == ML_BACKEND_STATUS_OK && ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_RELU_BACKWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        for (index = 0u; index < count; ++index)
            staged[index] = pre_activation[index] > 0.0f
                ? d_out[index]
                : 0.0f;
        memcpy(d_input->_handle, staged, size_bytes);
    }
    free(staged);
    return status;
}

static ml_backend_status ml_host_bias_add_f32(
    ml_backend* backend,
    const void* input_handle,
    const void* bias_handle,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const size_t count = rows * columns;
    const size_t size_bytes = count * sizeof(float);
    const float* input = (const float*)input_handle;
    const float* bias = (const float*)bias_handle;
    float* staged = NULL;
    size_t index;
    ml_backend_status status;
    if (!all_finite_f32(input, count) || !all_finite_f32(bias, columns))
        return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_host_allocate(backend, size_bytes, (void**)&staged);
    if (status == ML_BACKEND_STATUS_OK && ml_backend_mock_should_fail(
            backend, ML_BACKEND_MOCK_FAIL_BIAS_ADD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        for (index = 0u; index < count; ++index) {
            const double value = (double)input[index] +
                                 (double)bias[index % columns];
            if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
                status = ML_BACKEND_STATUS_INVALID_STATE;
                break;
            }
            staged[index] = (float)value;
        }
    }
    if (status == ML_BACKEND_STATUS_OK)
        memcpy(out->_handle, staged, size_bytes);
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
    ml_host_causal_attention_f32,
    ml_host_causal_attention_backward_f32,
    ml_host_residual_add_f32,
    ml_host_relu_f32,
    ml_host_relu_backward_f32,
    ml_host_bias_add_f32,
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
    if (rows > (size_t)INT_MAX || columns > (size_t)INT_MAX)
        return ML_BACKEND_STATUS_OVERFLOW;
    if (rows > SIZE_MAX / columns) return ML_BACKEND_STATUS_OVERFLOW;
    element_count = rows * columns;
    return ml_backend_buffer_size(element_count, sizeof(float), out_size);
}

static int ml_backend_buffer_ranges_overlap(
    const ml_device_buffer* first,
    size_t first_size,
    const ml_device_buffer* second,
    size_t second_size);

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
    status = ml_backend_gemm_buffer_size(m, k, &a_size);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_gemm_buffer_size(k, n, &b_size);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_gemm_buffer_size(m, n, &c_size);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (a->size_bytes < a_size || b->size_bytes < b_size ||
        c->size_bytes < c_size)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (ml_backend_buffer_ranges_overlap(c, c_size, a, a_size) ||
        ml_backend_buffer_ranges_overlap(c, c_size, b, b_size))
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

static int ml_backend_buffer_ranges_overlap(
    const ml_device_buffer* first,
    size_t first_size,
    const ml_device_buffer* second,
    size_t second_size) {
    const uintptr_t first_start = (uintptr_t)first->_handle;
    const uintptr_t second_start = (uintptr_t)second->_handle;
    uintptr_t first_end;
    uintptr_t second_end;
    if (first_size > UINTPTR_MAX - first_start ||
        second_size > UINTPTR_MAX - second_start)
        return 1;
    first_end = first_start + first_size;
    second_end = second_start + second_size;
    return first_start < second_end && second_start < first_end;
}

static ml_backend_status ml_backend_attention_sizes(
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads,
    size_t* out_head_dim,
    size_t* out_group_count,
    size_t* out_value_bytes,
    size_t* out_attention_bytes) {
    size_t head_dim;
    size_t group_count;
    size_t head_rows;
    size_t value_bytes;
    size_t attention_bytes;
    ml_backend_status status;
    if (out_head_dim == NULL || out_group_count == NULL ||
        out_value_bytes == NULL || out_attention_bytes == NULL ||
        batch_size == 0u || sequence_length == 0u || d_model == 0u ||
        n_heads == 0u || d_model % n_heads != 0u)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    head_dim = d_model / n_heads;
    if (batch_size > SIZE_MAX / n_heads)
        return ML_BACKEND_STATUS_OVERFLOW;
    group_count = batch_size * n_heads;
    if (group_count > SIZE_MAX / sequence_length)
        return ML_BACKEND_STATUS_OVERFLOW;
    head_rows = group_count * sequence_length;
    status = ml_backend_matrix_size(head_rows, head_dim, &value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_matrix_size(head_rows,
                                    sequence_length,
                                    &attention_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    *out_head_dim = head_dim;
    *out_group_count = group_count;
    *out_value_bytes = value_bytes;
    *out_attention_bytes = attention_bytes;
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
    if (ml_backend_buffer_ranges_overlap(out, out_bytes, table, table_bytes) ||
        ml_backend_buffer_ranges_overlap(out, out_bytes, indices, index_count))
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
    if (ml_backend_buffer_ranges_overlap(
            d_table, table_bytes, indices, index_count) ||
        ml_backend_buffer_ranges_overlap(
            d_table, table_bytes, d_out, d_out_bytes))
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
    if (ml_backend_buffer_ranges_overlap(out, matrix_bytes, x, matrix_bytes) ||
        ml_backend_buffer_ranges_overlap(
            out, matrix_bytes, gamma, feature_bytes) ||
        ml_backend_buffer_ranges_overlap(
            out, matrix_bytes, beta, feature_bytes))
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
    if (ml_backend_buffer_ranges_overlap(
            packed_out, total_bytes, x, matrix_bytes) ||
        ml_backend_buffer_ranges_overlap(
            packed_out, total_bytes, gamma, feature_bytes) ||
        ml_backend_buffer_ranges_overlap(
            packed_out, total_bytes, dy, matrix_bytes))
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

ml_backend_status ml_backend_causal_attention_f32(
    ml_backend* backend,
    const ml_device_buffer* q,
    const ml_device_buffer* k,
    const ml_device_buffer* v,
    ml_device_buffer* out,
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads) {
    const ml_backend_operations* operations;
    size_t head_dim;
    size_t group_count;
    size_t value_bytes;
    size_t attention_bytes;
    ml_backend_status status = ml_backend_attention_sizes(
        batch_size,
        sequence_length,
        d_model,
        n_heads,
        &head_dim,
        &group_count,
        &value_bytes,
        &attention_bytes);
    (void)head_dim;
    (void)group_count;
    (void)attention_bytes;
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_validate_owned_buffer(backend, q, value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, k, value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, v, value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, out, value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (ml_backend_buffer_ranges_overlap(out, value_bytes, q, value_bytes) ||
        ml_backend_buffer_ranges_overlap(out, value_bytes, k, value_bytes) ||
        ml_backend_buffer_ranges_overlap(out, value_bytes, v, value_bytes))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->causal_attention_f32(backend,
                                             q->_handle,
                                             k->_handle,
                                             v->_handle,
                                             out,
                                             batch_size,
                                             sequence_length,
                                             d_model,
                                             n_heads);
}

ml_backend_status ml_backend_causal_attention_backward_layout(
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads,
    size_t* out_dk_offset_bytes,
    size_t* out_dv_offset_bytes,
    size_t* out_total_size_bytes) {
    size_t head_dim;
    size_t group_count;
    size_t value_bytes;
    size_t attention_bytes;
    size_t dv_offset;
    size_t total_size;
    ml_backend_status status;
    if (out_dk_offset_bytes == NULL || out_dv_offset_bytes == NULL ||
        out_total_size_bytes == NULL ||
        out_dk_offset_bytes == out_dv_offset_bytes ||
        out_dk_offset_bytes == out_total_size_bytes ||
        out_dv_offset_bytes == out_total_size_bytes)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    status = ml_backend_attention_sizes(batch_size,
                                         sequence_length,
                                         d_model,
                                         n_heads,
                                         &head_dim,
                                         &group_count,
                                         &value_bytes,
                                         &attention_bytes);
    (void)head_dim;
    (void)group_count;
    (void)attention_bytes;
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (value_bytes > SIZE_MAX - value_bytes)
        return ML_BACKEND_STATUS_OVERFLOW;
    dv_offset = value_bytes + value_bytes;
    if (dv_offset > SIZE_MAX - value_bytes)
        return ML_BACKEND_STATUS_OVERFLOW;
    total_size = dv_offset + value_bytes;
    *out_dk_offset_bytes = value_bytes;
    *out_dv_offset_bytes = dv_offset;
    *out_total_size_bytes = total_size;
    return ML_BACKEND_STATUS_OK;
}

ml_backend_status ml_backend_causal_attention_backward_f32(
    ml_backend* backend,
    const ml_device_buffer* q,
    const ml_device_buffer* k,
    const ml_device_buffer* v,
    const ml_device_buffer* d_out,
    ml_device_buffer* packed_out,
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads) {
    const ml_backend_operations* operations;
    size_t head_dim;
    size_t group_count;
    size_t value_bytes;
    size_t attention_bytes;
    size_t dk_offset;
    size_t dv_offset;
    size_t total_size;
    ml_backend_status status = ml_backend_attention_sizes(
        batch_size,
        sequence_length,
        d_model,
        n_heads,
        &head_dim,
        &group_count,
        &value_bytes,
        &attention_bytes);
    (void)head_dim;
    (void)group_count;
    (void)attention_bytes;
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_causal_attention_backward_layout(
        batch_size,
        sequence_length,
        d_model,
        n_heads,
        &dk_offset,
        &dv_offset,
        &total_size);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_validate_owned_buffer(backend, q, value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, k, value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, v, value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, d_out, value_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, packed_out, total_size);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (ml_backend_buffer_ranges_overlap(
            packed_out, total_size, q, value_bytes) ||
        ml_backend_buffer_ranges_overlap(
            packed_out, total_size, k, value_bytes) ||
        ml_backend_buffer_ranges_overlap(
            packed_out, total_size, v, value_bytes) ||
        ml_backend_buffer_ranges_overlap(
            packed_out, total_size, d_out, value_bytes))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->causal_attention_backward_f32(backend,
                                                      q->_handle,
                                                      k->_handle,
                                                      v->_handle,
                                                      d_out->_handle,
                                                      packed_out,
                                                      batch_size,
                                                      sequence_length,
                                                      d_model,
                                                      n_heads);
}

ml_backend_status ml_backend_residual_add_f32(
    ml_backend* backend,
    const ml_device_buffer* left,
    const ml_device_buffer* right,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const ml_backend_operations* operations;
    size_t matrix_bytes;
    ml_backend_status status = ml_backend_matrix_size(
        rows, columns, &matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_validate_owned_buffer(backend, left, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, right, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, out, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (ml_backend_buffer_ranges_overlap(
            out, matrix_bytes, left, matrix_bytes) ||
        ml_backend_buffer_ranges_overlap(
            out, matrix_bytes, right, matrix_bytes))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->residual_add_f32(backend,
                                         left->_handle,
                                         right->_handle,
                                         out,
                                         rows,
                                         columns);
}

ml_backend_status ml_backend_relu_f32(
    ml_backend* backend,
    const ml_device_buffer* input,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const ml_backend_operations* operations;
    size_t matrix_bytes;
    ml_backend_status status = ml_backend_matrix_size(
        rows, columns, &matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_validate_owned_buffer(backend, input, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, out, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (ml_backend_buffer_ranges_overlap(
            out, matrix_bytes, input, matrix_bytes))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->relu_f32(
        backend, input->_handle, out, rows, columns);
}

ml_backend_status ml_backend_relu_backward_f32(
    ml_backend* backend,
    const ml_device_buffer* pre_activation,
    const ml_device_buffer* d_out,
    ml_device_buffer* d_input,
    size_t rows,
    size_t columns) {
    const ml_backend_operations* operations;
    size_t matrix_bytes;
    ml_backend_status status = ml_backend_matrix_size(
        rows, columns, &matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_validate_owned_buffer(
        backend, pre_activation, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, d_out, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, d_input, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (ml_backend_buffer_ranges_overlap(
            d_input, matrix_bytes, pre_activation, matrix_bytes) ||
        ml_backend_buffer_ranges_overlap(
            d_input, matrix_bytes, d_out, matrix_bytes))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->relu_backward_f32(backend,
                                          pre_activation->_handle,
                                          d_out->_handle,
                                          d_input,
                                          rows,
                                          columns);
}

ml_backend_status ml_backend_bias_add_f32(
    ml_backend* backend,
    const ml_device_buffer* input,
    const ml_device_buffer* bias,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const ml_backend_operations* operations;
    size_t matrix_bytes;
    size_t bias_bytes;
    ml_backend_status status = ml_backend_matrix_size(
        rows, columns, &matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_buffer_size(columns, sizeof(float), &bias_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (!ml_backend_is_valid(backend)) return ML_BACKEND_STATUS_INVALID_STATE;
    status = ml_backend_validate_owned_buffer(backend, input, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, bias, bias_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_validate_owned_buffer(backend, out, matrix_bytes);
    if (status != ML_BACKEND_STATUS_OK) return status;
    if (ml_backend_buffer_ranges_overlap(
            out, matrix_bytes, input, matrix_bytes) ||
        ml_backend_buffer_ranges_overlap(
            out, matrix_bytes, bias, bias_bytes))
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    operations = (const ml_backend_operations*)backend->_operations;
    return operations->bias_add_f32(backend,
                                     input->_handle,
                                     bias->_handle,
                                     out,
                                     rows,
                                     columns);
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
