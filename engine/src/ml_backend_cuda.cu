#include "ml_backend_internal.h"

#include <cuda_runtime_api.h>
#include <cublasLt.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef struct {
    int fail_next_gemm;
    int fail_next_model_operation;
    size_t fail_temporary_allocation_occurrence;
    size_t temporary_allocation_count;
} ml_cuda_context;

enum {
    ML_CUDA_NUMERIC_OK = 0,
    ML_CUDA_INVALID_ARGUMENT = 1,
    ML_CUDA_INVALID_STATE = 2
};

static __device__ void ml_cuda_set_numeric_status(int* status, int value) {
    (void)atomicCAS(status, ML_CUDA_NUMERIC_OK, value);
}

static __global__ void ml_cuda_validate_finite_kernel(const float* values,
                                                       size_t count,
                                                       int* status) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += stride) {
        if (!isfinite(static_cast<double>(values[index])))
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
    }
}

static __global__ void ml_cuda_validate_indices_kernel(
    const uint8_t* indices,
    size_t index_count,
    size_t table_rows,
    int* status) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < index_count; index += stride) {
        if (static_cast<size_t>(indices[index]) >= table_rows)
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_ARGUMENT);
    }
}

static __global__ void ml_cuda_embedding_lookup_kernel(
    const float* table,
    const uint8_t* indices,
    float* out,
    size_t table_rows,
    size_t width,
    size_t index_count,
    int* status) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t count = index_count * width;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += stride) {
        const size_t row = index / width;
        const size_t column = index - row * width;
        const size_t table_row = static_cast<size_t>(indices[row]);
        if (table_row >= table_rows) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_ARGUMENT);
        } else {
            out[index] = table[table_row * width + column];
        }
    }
}

static __global__ void ml_cuda_embedding_backward_kernel(
    float* staged_table,
    const uint8_t* indices,
    const float* d_out,
    size_t table_rows,
    size_t width,
    size_t index_count,
    int* status) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t count = table_rows * width;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += stride) {
        const size_t table_row = index / width;
        const size_t column = index - table_row * width;
        double row_sum = 0.0;
        double update;
        size_t token;
        for (token = 0u; token < index_count; ++token) {
            const size_t selected = static_cast<size_t>(indices[token]);
            if (selected >= table_rows) {
                ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_ARGUMENT);
            } else if (selected == table_row) {
                row_sum += static_cast<double>(d_out[token * width + column]);
            }
        }
        update = static_cast<double>(staged_table[index]) + row_sum;
        if (!isfinite(update) || update > static_cast<double>(FLT_MAX) ||
            update < -static_cast<double>(FLT_MAX)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
        } else {
            staged_table[index] = static_cast<float>(update);
        }
    }
}

static __global__ void ml_cuda_layernorm_forward_kernel(
    const float* x,
    const float* gamma,
    const float* beta,
    float* out,
    size_t rows,
    size_t columns,
    float epsilon,
    int* status) {
    size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; row < rows; row += stride) {
        const float* row_x = x + row * columns;
        float* row_out = out + row * columns;
        double sum = 0.0;
        double mean;
        double variance;
        double rstd;
        size_t column;
        for (column = 0u; column < columns; ++column)
            sum += static_cast<double>(row_x[column]);
        mean = sum / static_cast<double>(columns);
        sum = 0.0;
        for (column = 0u; column < columns; ++column) {
            const double centered = static_cast<double>(row_x[column]) - mean;
            sum += centered * centered;
        }
        variance = sum / static_cast<double>(columns);
        rstd = 1.0 / sqrt(variance + static_cast<double>(epsilon));
        if (!isfinite(mean) || !isfinite(variance) || !isfinite(rstd)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
            continue;
        }
        for (column = 0u; column < columns; ++column) {
            const double normalized =
                (static_cast<double>(row_x[column]) - mean) * rstd;
            const double result = normalized * static_cast<double>(gamma[column]) +
                                  static_cast<double>(beta[column]);
            if (!isfinite(result) || result > static_cast<double>(FLT_MAX) ||
                result < -static_cast<double>(FLT_MAX)) {
                ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
            } else {
                row_out[column] = static_cast<float>(result);
            }
        }
    }
}

static __global__ void ml_cuda_layernorm_dx_kernel(
    const float* x,
    const float* gamma,
    const float* dy,
    float* dx,
    size_t rows,
    size_t columns,
    float epsilon,
    int* status) {
    size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; row < rows; row += stride) {
        const float* row_x = x + row * columns;
        const float* row_dy = dy + row * columns;
        float* row_dx = dx + row * columns;
        double sum = 0.0;
        double mean;
        double variance;
        double rstd;
        double mean_dxhat;
        double mean_dxhat_xhat;
        size_t column;
        for (column = 0u; column < columns; ++column)
            sum += static_cast<double>(row_x[column]);
        mean = sum / static_cast<double>(columns);
        sum = 0.0;
        for (column = 0u; column < columns; ++column) {
            const double centered = static_cast<double>(row_x[column]) - mean;
            sum += centered * centered;
        }
        variance = sum / static_cast<double>(columns);
        rstd = 1.0 / sqrt(variance + static_cast<double>(epsilon));
        sum = 0.0;
        for (column = 0u; column < columns; ++column)
            sum += static_cast<double>(row_dy[column]) *
                   static_cast<double>(gamma[column]);
        mean_dxhat = sum / static_cast<double>(columns);
        sum = 0.0;
        for (column = 0u; column < columns; ++column) {
            const double xhat =
                (static_cast<double>(row_x[column]) - mean) * rstd;
            const double dxhat = static_cast<double>(row_dy[column]) *
                                 static_cast<double>(gamma[column]);
            sum += dxhat * xhat;
        }
        mean_dxhat_xhat = sum / static_cast<double>(columns);
        if (!isfinite(mean) || !isfinite(variance) || !isfinite(rstd) ||
            !isfinite(mean_dxhat) || !isfinite(mean_dxhat_xhat)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
            continue;
        }
        for (column = 0u; column < columns; ++column) {
            const double xhat =
                (static_cast<double>(row_x[column]) - mean) * rstd;
            const double dxhat = static_cast<double>(row_dy[column]) *
                                 static_cast<double>(gamma[column]);
            const double result = rstd *
                (dxhat - mean_dxhat - xhat * mean_dxhat_xhat);
            if (!isfinite(result) || result > static_cast<double>(FLT_MAX) ||
                result < -static_cast<double>(FLT_MAX)) {
                ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
            } else {
                row_dx[column] = static_cast<float>(result);
            }
        }
    }
}

static __global__ void ml_cuda_layernorm_feature_grad_kernel(
    const float* x,
    const float* dy,
    float* dgamma,
    float* dbeta,
    size_t rows,
    size_t columns,
    float epsilon,
    int* status) {
    size_t column = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; column < columns; column += stride) {
        double gamma_sum = 0.0;
        double beta_sum = 0.0;
        size_t row;
        for (row = 0u; row < rows; ++row) {
            const float* row_x = x + row * columns;
            double sum = 0.0;
            double mean;
            double variance;
            double rstd;
            size_t feature;
            for (feature = 0u; feature < columns; ++feature)
                sum += static_cast<double>(row_x[feature]);
            mean = sum / static_cast<double>(columns);
            sum = 0.0;
            for (feature = 0u; feature < columns; ++feature) {
                const double centered =
                    static_cast<double>(row_x[feature]) - mean;
                sum += centered * centered;
            }
            variance = sum / static_cast<double>(columns);
            rstd = 1.0 / sqrt(variance + static_cast<double>(epsilon));
            gamma_sum += static_cast<double>(dy[row * columns + column]) *
                         (static_cast<double>(row_x[column]) - mean) * rstd;
            beta_sum += static_cast<double>(dy[row * columns + column]);
        }
        if (!isfinite(gamma_sum) || !isfinite(beta_sum) ||
            gamma_sum > static_cast<double>(FLT_MAX) ||
            gamma_sum < -static_cast<double>(FLT_MAX) ||
            beta_sum > static_cast<double>(FLT_MAX) ||
            beta_sum < -static_cast<double>(FLT_MAX)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
        } else {
            dgamma[column] = static_cast<float>(gamma_sum);
            dbeta[column] = static_cast<float>(beta_sum);
        }
    }
}

static __global__ void ml_cuda_attention_probabilities_kernel(
    const float* q,
    const float* k,
    float* probabilities,
    size_t group_count,
    size_t sequence_length,
    size_t head_dim,
    int* status) {
    size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_count = group_count * sequence_length;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const double scale = 1.0 / sqrt(static_cast<double>(head_dim));
    for (; row < row_count; row += stride) {
        const size_t group = row / sequence_length;
        const size_t query = row - group * sequence_length;
        const size_t group_base = group * sequence_length;
        float* probability_row = probabilities + row * sequence_length;
        double maximum = -INFINITY;
        double denominator = 0.0;
        size_t key;
        size_t channel;
        for (key = 0u; key <= query; ++key) {
            const size_t key_row = group_base + key;
            double dot = 0.0;
            double score;
            for (channel = 0u; channel < head_dim; ++channel) {
                dot += static_cast<double>(q[row * head_dim + channel]) *
                       static_cast<double>(k[key_row * head_dim + channel]);
            }
            score = dot * scale;
            if (!isfinite(score) || score > static_cast<double>(FLT_MAX) ||
                score < -static_cast<double>(FLT_MAX)) {
                ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
                return;
            }
            probability_row[key] = static_cast<float>(score);
            if (score > maximum) maximum = score;
        }
        for (key = 0u; key <= query; ++key) {
            const double value = exp(
                static_cast<double>(probability_row[key]) - maximum);
            if (!isfinite(value)) {
                ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
                return;
            }
            probability_row[key] = static_cast<float>(value);
            denominator += value;
        }
        if (!(denominator > 0.0) || !isfinite(denominator)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
            return;
        }
        for (key = 0u; key <= query; ++key) {
            probability_row[key] = static_cast<float>(
                static_cast<double>(probability_row[key]) / denominator);
        }
        for (key = query + 1u; key < sequence_length; ++key)
            probability_row[key] = 0.0f;
    }
}

static __global__ void ml_cuda_attention_output_kernel(
    const float* probabilities,
    const float* v,
    float* out,
    size_t value_count,
    size_t sequence_length,
    size_t head_dim,
    int* status) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < value_count; index += stride) {
        const size_t row = index / head_dim;
        const size_t channel = index - row * head_dim;
        const size_t group = row / sequence_length;
        const size_t query = row - group * sequence_length;
        const size_t group_base = group * sequence_length;
        const float* probability_row =
            probabilities + row * sequence_length;
        double result = 0.0;
        size_t key;
        for (key = 0u; key <= query; ++key) {
            result += static_cast<double>(probability_row[key]) *
                      static_cast<double>(
                          v[(group_base + key) * head_dim + channel]);
        }
        if (!isfinite(result) || result > static_cast<double>(FLT_MAX) ||
            result < -static_cast<double>(FLT_MAX)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
        } else {
            out[index] = static_cast<float>(result);
        }
    }
}

static __global__ void ml_cuda_attention_scores_backward_kernel(
    const float* probabilities,
    const float* v,
    const float* d_out,
    float* d_scores,
    size_t group_count,
    size_t sequence_length,
    size_t head_dim,
    int* status) {
    size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t row_count = group_count * sequence_length;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const double scale = 1.0 / sqrt(static_cast<double>(head_dim));
    for (; row < row_count; row += stride) {
        const size_t group = row / sequence_length;
        const size_t query = row - group * sequence_length;
        const size_t group_base = group * sequence_length;
        const float* probability_row =
            probabilities + row * sequence_length;
        float* score_row = d_scores + row * sequence_length;
        double softmax_dot = 0.0;
        size_t key;
        size_t channel;
        for (key = 0u; key <= query; ++key) {
            const size_t key_row = group_base + key;
            double d_attention = 0.0;
            for (channel = 0u; channel < head_dim; ++channel) {
                d_attention +=
                    static_cast<double>(d_out[row * head_dim + channel]) *
                    static_cast<double>(v[key_row * head_dim + channel]);
            }
            if (!isfinite(d_attention) ||
                d_attention > static_cast<double>(FLT_MAX) ||
                d_attention < -static_cast<double>(FLT_MAX)) {
                ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
                return;
            }
            score_row[key] = static_cast<float>(d_attention);
            softmax_dot +=
                static_cast<double>(probability_row[key]) * d_attention;
        }
        if (!isfinite(softmax_dot)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
            return;
        }
        for (key = 0u; key <= query; ++key) {
            const double score =
                static_cast<double>(probability_row[key]) *
                (static_cast<double>(score_row[key]) - softmax_dot) * scale;
            if (!isfinite(score) || score > static_cast<double>(FLT_MAX) ||
                score < -static_cast<double>(FLT_MAX)) {
                ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
                return;
            }
            score_row[key] = static_cast<float>(score);
        }
        for (key = query + 1u; key < sequence_length; ++key)
            score_row[key] = 0.0f;
    }
}

static __global__ void ml_cuda_attention_gradients_kernel(
    const float* q,
    const float* k,
    const float* probabilities,
    const float* d_scores,
    const float* d_out,
    float* packed_out,
    size_t value_count,
    size_t sequence_length,
    size_t head_dim,
    int* status) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_count = value_count * 3u;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < total_count; index += stride) {
        const size_t component = index / value_count;
        const size_t local = index - component * value_count;
        const size_t row = local / head_dim;
        const size_t channel = local - row * head_dim;
        const size_t group = row / sequence_length;
        const size_t position = row - group * sequence_length;
        const size_t group_base = group * sequence_length;
        double result = 0.0;
        size_t other;
        if (component == 0u) {
            for (other = 0u; other <= position; ++other) {
                result += static_cast<double>(
                              d_scores[row * sequence_length + other]) *
                          static_cast<double>(
                              k[(group_base + other) * head_dim + channel]);
            }
        } else if (component == 1u) {
            for (other = position; other < sequence_length; ++other) {
                const size_t query_row = group_base + other;
                result += static_cast<double>(
                              d_scores[query_row * sequence_length + position]) *
                          static_cast<double>(
                              q[query_row * head_dim + channel]);
            }
        } else {
            for (other = position; other < sequence_length; ++other) {
                const size_t query_row = group_base + other;
                result += static_cast<double>(
                              probabilities[query_row * sequence_length + position]) *
                          static_cast<double>(
                              d_out[query_row * head_dim + channel]);
            }
        }
        if (!isfinite(result) || result > static_cast<double>(FLT_MAX) ||
            result < -static_cast<double>(FLT_MAX)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
        } else {
            packed_out[index] = static_cast<float>(result);
        }
    }
}

static __global__ void ml_cuda_residual_add_kernel(
    const float* left,
    const float* right,
    float* out,
    size_t count,
    int* status) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += stride) {
        const double value = static_cast<double>(left[index]) +
                             static_cast<double>(right[index]);
        if (!isfinite(value) || value > static_cast<double>(FLT_MAX) ||
            value < -static_cast<double>(FLT_MAX)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
        } else {
            out[index] = static_cast<float>(value);
        }
    }
}

static __global__ void ml_cuda_relu_kernel(
    const float* input,
    float* out,
    size_t count) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += stride)
        out[index] = input[index] > 0.0f ? input[index] : 0.0f;
}

static __global__ void ml_cuda_relu_backward_kernel(
    const float* pre_activation,
    const float* d_out,
    float* d_input,
    size_t count) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += stride)
        d_input[index] = pre_activation[index] > 0.0f
            ? d_out[index]
            : 0.0f;
}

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

static __global__ void ml_cuda_bias_add_kernel(
    const float* input,
    const float* bias,
    float* out,
    size_t count,
    size_t columns,
    int* status) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (; index < count; index += stride) {
        const double value = static_cast<double>(input[index]) +
                             static_cast<double>(bias[index % columns]);
        if (!isfinite(value) || value > static_cast<double>(FLT_MAX) ||
            value < -static_cast<double>(FLT_MAX)) {
            ml_cuda_set_numeric_status(status, ML_CUDA_INVALID_STATE);
        } else {
            out[index] = static_cast<float>(value);
        }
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

static unsigned int ml_cuda_block_count(size_t count) {
    const size_t needed = (count - 1u) / 256u + 1u;
    return static_cast<unsigned int>(needed > 65535u ? 65535u : needed);
}

static ml_backend_status ml_cuda_launch_status(void) {
    return ml_cuda_runtime_status(cudaGetLastError());
}

static ml_backend_status ml_cuda_temporary_allocate(ml_backend* backend,
                                                     size_t size_bytes,
                                                     void** out_allocation) {
    ml_cuda_context* context =
        static_cast<ml_cuda_context*>(backend->_context);
    void* allocation = nullptr;
    cudaError_t runtime_status;
    if (context != nullptr &&
        context->fail_temporary_allocation_occurrence != 0u) {
        context->temporary_allocation_count += 1u;
        if (context->temporary_allocation_count ==
            context->fail_temporary_allocation_occurrence) {
            context->fail_temporary_allocation_occurrence = 0u;
            context->temporary_allocation_count = 0u;
            return ML_BACKEND_STATUS_OUT_OF_MEMORY;
        }
    }
    runtime_status = cudaMalloc(&allocation, size_bytes);
    if (runtime_status != cudaSuccess) (void)cudaGetLastError();
    if (runtime_status == cudaErrorInvalidValue)
        return ML_BACKEND_STATUS_OUT_OF_MEMORY;
    if (runtime_status != cudaSuccess)
        return ml_cuda_runtime_status(runtime_status);
    *out_allocation = allocation;
    return ML_BACKEND_STATUS_OK;
}

static ml_backend_status ml_cuda_stage_output(ml_backend* backend,
                                               const ml_device_buffer* output,
                                               void** out_staged) {
    ml_backend_status status = ml_cuda_temporary_allocate(
        backend, output->size_bytes, out_staged);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_copy_status(cudaMemcpy(*out_staged,
                                            output->_handle,
                                            output->size_bytes,
                                            cudaMemcpyDeviceToDevice));
    return status;
}

static int ml_cuda_should_fail_model_operation(
    ml_backend* backend,
    ml_backend_mock_operation operation) {
    ml_cuda_context* context =
        static_cast<ml_cuda_context*>(backend->_context);
    if (context == nullptr ||
        context->fail_next_model_operation != static_cast<int>(operation))
        return 0;
    context->fail_next_model_operation = ML_BACKEND_NO_MOCK_FAULT;
    return 1;
}

static ml_backend_status ml_cuda_numeric_status(int numeric_status) {
    if (numeric_status == ML_CUDA_INVALID_ARGUMENT)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    if (numeric_status == ML_CUDA_INVALID_STATE)
        return ML_BACKEND_STATUS_INVALID_STATE;
    return numeric_status == ML_CUDA_NUMERIC_OK
        ? ML_BACKEND_STATUS_OK
        : ML_BACKEND_STATUS_DEVICE_ERROR;
}

static ml_backend_status ml_cuda_finish_single_output(
    ml_device_buffer* output,
    void* staged_output,
    int* device_numeric_status,
    void* temporary_a,
    void* temporary_b,
    ml_backend_status status) {
    int numeric_status = ML_CUDA_NUMERIC_OK;
    ml_backend_status cleanup_status = ML_BACKEND_STATUS_OK;
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_sync_status(cudaDeviceSynchronize());
    if (status == ML_BACKEND_STATUS_OK) {
        status = ml_cuda_copy_status(cudaMemcpy(&numeric_status,
                                                device_numeric_status,
                                                sizeof(numeric_status),
                                                cudaMemcpyDeviceToHost));
    }
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_numeric_status(numeric_status);
    if (device_numeric_status != nullptr) {
        cleanup_status = ml_cuda_runtime_status(cudaFree(device_numeric_status));
        if (status == ML_BACKEND_STATUS_OK)
            status = cleanup_status;
    }
    if (temporary_b != nullptr) {
        cleanup_status = ml_cuda_runtime_status(cudaFree(temporary_b));
        if (status == ML_BACKEND_STATUS_OK)
            status = cleanup_status;
    }
    if (temporary_a != nullptr) {
        cleanup_status = ml_cuda_runtime_status(cudaFree(temporary_a));
        if (status == ML_BACKEND_STATUS_OK)
            status = cleanup_status;
    }
    if (status == ML_BACKEND_STATUS_OK) {
        status = ml_cuda_runtime_status(cudaFree(output->_handle));
        if (status == ML_BACKEND_STATUS_OK) {
            output->_handle = staged_output;
            staged_output = nullptr;
        }
    }
    if (staged_output != nullptr) {
        cleanup_status = ml_cuda_runtime_status(cudaFree(staged_output));
        if (status == ML_BACKEND_STATUS_OK)
            status = cleanup_status;
    }
    return status;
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
    const size_t a_count = m * k;
    const size_t b_count = k * n;
    const size_t c_count = m * n;
    int returned_results = 0;
    int numeric_status_value = ML_CUDA_NUMERIC_OK;
    int* numeric_status = nullptr;
    void* staged_result = nullptr;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    ml_backend_status status = ml_cuda_select(backend);
    ml_backend_status cleanup_status = ML_BACKEND_STATUS_OK;
    cublasStatus_t library_status = CUBLAS_STATUS_SUCCESS;
    cublasStatus_t destroy_status;
    ml_cuda_context* context = static_cast<ml_cuda_context*>(backend->_context);

    std::memset(&heuristic, 0, sizeof(heuristic));
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, c, &staged_result);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend,
            sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(a_count), 256>>>(
            static_cast<const float*>(a), a_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(b_count), 256>>>(
            static_cast<const float*>(b), b_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_sync_status(cudaDeviceSynchronize());
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_copy_status(cudaMemcpy(&numeric_status_value,
                                                numeric_status,
                                                sizeof(numeric_status_value),
                                                cudaMemcpyDeviceToHost));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_numeric_status(numeric_status_value);

    if (status == ML_BACKEND_STATUS_OK) {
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
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(c_count), 256>>>(
            static_cast<const float*>(staged_result), c_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_sync_status(cudaDeviceSynchronize());
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_copy_status(cudaMemcpy(&numeric_status_value,
                                                numeric_status,
                                                sizeof(numeric_status_value),
                                                cudaMemcpyDeviceToHost));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_numeric_status(numeric_status_value);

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
    if (numeric_status != nullptr) {
        cudaError_t free_status = cudaFree(numeric_status);
        if (status == ML_BACKEND_STATUS_OK)
            status = ml_cuda_runtime_status(free_status);
    }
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

static ml_backend_status ml_cuda_embedding_lookup_f32(
    ml_backend* backend,
    const void* table,
    const void* indices,
    ml_device_buffer* out,
    size_t table_rows,
    size_t width,
    size_t index_count) {
    const size_t table_count = table_rows * width;
    const size_t out_count = index_count * width;
    void* staged = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, out, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend, sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_EMBEDDING_LOOKUP))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_indices_kernel<<<ml_cuda_block_count(index_count), 256>>>(
            static_cast<const uint8_t*>(indices),
            index_count,
            table_rows,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(table_count), 256>>>(
            static_cast<const float*>(table), table_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_embedding_lookup_kernel<<<ml_cuda_block_count(out_count), 256>>>(
            static_cast<const float*>(table),
            static_cast<const uint8_t*>(indices),
            static_cast<float*>(staged),
            table_rows,
            width,
            index_count,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        out, staged, numeric_status, nullptr, nullptr, status);
}

static ml_backend_status ml_cuda_embedding_backward_f32(
    ml_backend* backend,
    ml_device_buffer* d_table,
    const void* indices,
    const void* d_out,
    size_t table_rows,
    size_t width,
    size_t index_count) {
    const size_t table_count = table_rows * width;
    const size_t d_out_count = index_count * width;
    void* staged = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, d_table, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend, sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_EMBEDDING_BACKWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_indices_kernel<<<ml_cuda_block_count(index_count), 256>>>(
            static_cast<const uint8_t*>(indices),
            index_count,
            table_rows,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(table_count), 256>>>(
            static_cast<const float*>(d_table->_handle),
            table_count,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(d_out_count), 256>>>(
            static_cast<const float*>(d_out), d_out_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_embedding_backward_kernel<<<ml_cuda_block_count(table_count), 256>>>(
            static_cast<float*>(staged),
            static_cast<const uint8_t*>(indices),
            static_cast<const float*>(d_out),
            table_rows,
            width,
            index_count,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        d_table, staged, numeric_status, nullptr, nullptr, status);
}

static ml_backend_status ml_cuda_layernorm_f32(
    ml_backend* backend,
    const void* x,
    const void* gamma,
    const void* beta,
    ml_device_buffer* out,
    size_t rows,
    size_t columns,
    float epsilon) {
    const size_t matrix_count = rows * columns;
    void* staged = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, out, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend, sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_LAYERNORM_FORWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(matrix_count), 256>>>(
            static_cast<const float*>(x), matrix_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(columns), 256>>>(
            static_cast<const float*>(gamma), columns, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(columns), 256>>>(
            static_cast<const float*>(beta), columns, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_layernorm_forward_kernel<<<ml_cuda_block_count(rows), 256>>>(
            static_cast<const float*>(x),
            static_cast<const float*>(gamma),
            static_cast<const float*>(beta),
            static_cast<float*>(staged),
            rows,
            columns,
            epsilon,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        out, staged, numeric_status, nullptr, nullptr, status);
}

static ml_backend_status ml_cuda_layernorm_backward_f32(
    ml_backend* backend,
    const void* x,
    const void* gamma,
    const void* dy,
    ml_device_buffer* packed_out,
    size_t rows,
    size_t columns,
    float epsilon) {
    const size_t matrix_count = rows * columns;
    size_t dgamma_offset;
    size_t dbeta_offset;
    size_t total_bytes;
    void* staged = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_backend_layernorm_backward_layout(rows,
                                                   columns,
                                                   &dgamma_offset,
                                                   &dbeta_offset,
                                                   &total_bytes);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_stage_output(backend, packed_out, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend, sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_LAYERNORM_BACKWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(matrix_count), 256>>>(
            static_cast<const float*>(x), matrix_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(columns), 256>>>(
            static_cast<const float*>(gamma), columns, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(matrix_count), 256>>>(
            static_cast<const float*>(dy), matrix_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_layernorm_dx_kernel<<<ml_cuda_block_count(rows), 256>>>(
            static_cast<const float*>(x),
            static_cast<const float*>(gamma),
            static_cast<const float*>(dy),
            static_cast<float*>(staged),
            rows,
            columns,
            epsilon,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_layernorm_feature_grad_kernel<<<ml_cuda_block_count(columns), 256>>>(
            static_cast<const float*>(x),
            static_cast<const float*>(dy),
            reinterpret_cast<float*>(
                static_cast<unsigned char*>(staged) + dgamma_offset),
            reinterpret_cast<float*>(
                static_cast<unsigned char*>(staged) + dbeta_offset),
            rows,
            columns,
            epsilon,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        packed_out, staged, numeric_status, nullptr, nullptr, status);
}

static ml_backend_status ml_cuda_causal_attention_f32(
    ml_backend* backend,
    const void* q,
    const void* k,
    const void* v,
    ml_device_buffer* out,
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads) {
    const size_t head_dim = d_model / n_heads;
    const size_t group_count = batch_size * n_heads;
    const size_t row_count = group_count * sequence_length;
    const size_t value_count = row_count * head_dim;
    const size_t probability_bytes =
        row_count * sequence_length * sizeof(float);
    void* staged = nullptr;
    void* probabilities = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, out, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend,
            sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend, probability_bytes, &probabilities);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_ATTENTION_FORWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(value_count), 256>>>(
            static_cast<const float*>(q), value_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(value_count), 256>>>(
            static_cast<const float*>(k), value_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(value_count), 256>>>(
            static_cast<const float*>(v), value_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_attention_probabilities_kernel<<<ml_cuda_block_count(row_count), 256>>>(
            static_cast<const float*>(q),
            static_cast<const float*>(k),
            static_cast<float*>(probabilities),
            group_count,
            sequence_length,
            head_dim,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_attention_output_kernel<<<ml_cuda_block_count(value_count), 256>>>(
            static_cast<const float*>(probabilities),
            static_cast<const float*>(v),
            static_cast<float*>(staged),
            value_count,
            sequence_length,
            head_dim,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        out, staged, numeric_status, probabilities, nullptr, status);
}

static ml_backend_status ml_cuda_causal_attention_backward_f32(
    ml_backend* backend,
    const void* q,
    const void* k,
    const void* v,
    const void* d_out,
    ml_device_buffer* packed_out,
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads) {
    const size_t head_dim = d_model / n_heads;
    const size_t group_count = batch_size * n_heads;
    const size_t row_count = group_count * sequence_length;
    const size_t value_count = row_count * head_dim;
    const size_t score_bytes = row_count * sequence_length * sizeof(float);
    void* staged = nullptr;
    void* probabilities = nullptr;
    void* d_scores = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, packed_out, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend,
            sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend, score_bytes, &probabilities);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(backend, score_bytes, &d_scores);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_ATTENTION_BACKWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(value_count), 256>>>(
            static_cast<const float*>(q), value_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(value_count), 256>>>(
            static_cast<const float*>(k), value_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(value_count), 256>>>(
            static_cast<const float*>(v), value_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(value_count), 256>>>(
            static_cast<const float*>(d_out), value_count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_attention_probabilities_kernel<<<ml_cuda_block_count(row_count), 256>>>(
            static_cast<const float*>(q),
            static_cast<const float*>(k),
            static_cast<float*>(probabilities),
            group_count,
            sequence_length,
            head_dim,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_attention_scores_backward_kernel<<<ml_cuda_block_count(row_count), 256>>>(
            static_cast<const float*>(probabilities),
            static_cast<const float*>(v),
            static_cast<const float*>(d_out),
            static_cast<float*>(d_scores),
            group_count,
            sequence_length,
            head_dim,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_attention_gradients_kernel<<<ml_cuda_block_count(value_count * 3u), 256>>>(
            static_cast<const float*>(q),
            static_cast<const float*>(k),
            static_cast<const float*>(probabilities),
            static_cast<const float*>(d_scores),
            static_cast<const float*>(d_out),
            static_cast<float*>(staged),
            value_count,
            sequence_length,
            head_dim,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        packed_out,
        staged,
        numeric_status,
        probabilities,
        d_scores,
        status);
}

static ml_backend_status ml_cuda_residual_add_f32(
    ml_backend* backend,
    const void* left,
    const void* right,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const size_t count = rows * columns;
    void* staged = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, out, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend,
            sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_RESIDUAL_ADD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(left), count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(right), count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_residual_add_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(left),
            static_cast<const float*>(right),
            static_cast<float*>(staged),
            count,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        out, staged, numeric_status, nullptr, nullptr, status);
}

static ml_backend_status ml_cuda_relu_f32(
    ml_backend* backend,
    const void* input,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const size_t count = rows * columns;
    void* staged = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, out, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend,
            sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_RELU_FORWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(input), count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_relu_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(input),
            static_cast<float*>(staged),
            count);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        out, staged, numeric_status, nullptr, nullptr, status);
}

static ml_backend_status ml_cuda_relu_backward_f32(
    ml_backend* backend,
    const void* pre_activation,
    const void* d_out,
    ml_device_buffer* d_input,
    size_t rows,
    size_t columns) {
    const size_t count = rows * columns;
    void* staged = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, d_input, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend,
            sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_RELU_BACKWARD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(pre_activation), count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(d_out), count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_relu_backward_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(pre_activation),
            static_cast<const float*>(d_out),
            static_cast<float*>(staged),
            count);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        d_input, staged, numeric_status, nullptr, nullptr, status);
}

static ml_backend_status ml_cuda_bias_add_f32(
    ml_backend* backend,
    const void* input,
    const void* bias,
    ml_device_buffer* out,
    size_t rows,
    size_t columns) {
    const size_t count = rows * columns;
    void* staged = nullptr;
    int* numeric_status = nullptr;
    ml_backend_status status = ml_cuda_select(backend);
    if (status != ML_BACKEND_STATUS_OK) return status;
    status = ml_cuda_stage_output(backend, out, &staged);
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_temporary_allocate(
            backend,
            sizeof(*numeric_status),
            reinterpret_cast<void**>(&numeric_status));
    if (status == ML_BACKEND_STATUS_OK)
        status = ml_cuda_runtime_status(
            cudaMemset(numeric_status, 0, sizeof(*numeric_status)));
    if (status == ML_BACKEND_STATUS_OK && ml_cuda_should_fail_model_operation(
            backend, ML_BACKEND_MOCK_FAIL_BIAS_ADD))
        status = ML_BACKEND_STATUS_DEVICE_ERROR;
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(input), count, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_validate_finite_kernel<<<ml_cuda_block_count(columns), 256>>>(
            static_cast<const float*>(bias), columns, numeric_status);
        status = ml_cuda_launch_status();
    }
    if (status == ML_BACKEND_STATUS_OK) {
        ml_cuda_bias_add_kernel<<<ml_cuda_block_count(count), 256>>>(
            static_cast<const float*>(input),
            static_cast<const float*>(bias),
            static_cast<float*>(staged),
            count,
            columns,
            numeric_status);
        status = ml_cuda_launch_status();
    }
    return ml_cuda_finish_single_output(
        out, staged, numeric_status, nullptr, nullptr, status);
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
    ml_cuda_embedding_lookup_f32,
    ml_cuda_embedding_backward_f32,
    ml_cuda_layernorm_f32,
    ml_cuda_layernorm_backward_f32,
    ml_cuda_causal_attention_f32,
    ml_cuda_causal_attention_backward_f32,
    ml_cuda_residual_add_f32,
    ml_cuda_relu_f32,
    ml_cuda_relu_backward_f32,
    ml_cuda_bias_add_f32,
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
    context->fail_next_model_operation = ML_BACKEND_NO_MOCK_FAULT;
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

extern "C" ml_backend_status ml_backend_cuda_test_fail_next_model_operation(
    ml_backend* backend,
    ml_backend_mock_operation operation) {
    ml_cuda_context* context;
    if (backend == nullptr || !ml_backend_is_valid(backend) ||
        backend->_kind != static_cast<int>(ML_BACKEND_KIND_CUDA))
        return ML_BACKEND_STATUS_INVALID_STATE;
    if (operation < ML_BACKEND_MOCK_FAIL_EMBEDDING_LOOKUP ||
        operation > ML_BACKEND_MOCK_FAIL_BIAS_ADD)
        return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    context = static_cast<ml_cuda_context*>(backend->_context);
    if (context == nullptr) return ML_BACKEND_STATUS_INVALID_STATE;
    context->fail_next_model_operation = static_cast<int>(operation);
    return ML_BACKEND_STATUS_OK;
}

extern "C" ml_backend_status
ml_backend_cuda_test_fail_next_temporary_allocation(ml_backend* backend,
                                                       size_t occurrence) {
    ml_cuda_context* context;
    if (backend == nullptr || !ml_backend_is_valid(backend) ||
        backend->_kind != static_cast<int>(ML_BACKEND_KIND_CUDA))
        return ML_BACKEND_STATUS_INVALID_STATE;
    if (occurrence == 0u) return ML_BACKEND_STATUS_INVALID_ARGUMENT;
    context = static_cast<ml_cuda_context*>(backend->_context);
    if (context == nullptr) return ML_BACKEND_STATUS_INVALID_STATE;
    context->fail_temporary_allocation_occurrence = occurrence;
    context->temporary_allocation_count = 0u;
    return ML_BACKEND_STATUS_OK;
}
