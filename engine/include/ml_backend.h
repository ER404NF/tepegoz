#ifndef ML_BACKEND_H
#define ML_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#include "ml_status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ML_BACKEND_DEVICE_NAME_CAPACITY 128u

typedef enum {
    ML_BACKEND_KIND_CPU = 0,
    ML_BACKEND_KIND_CUDA = 1,
    ML_BACKEND_KIND_MOCK = 2
} ml_backend_kind;

typedef enum {
    ML_BACKEND_STATUS_OK = 0,
    ML_BACKEND_STATUS_ERROR = 1,
    ML_BACKEND_STATUS_INVALID_ARGUMENT = 2,
    ML_BACKEND_STATUS_INVALID_STATE = 3,
    ML_BACKEND_STATUS_UNAVAILABLE = 4,
    ML_BACKEND_STATUS_OUT_OF_MEMORY = 5,
    ML_BACKEND_STATUS_OVERFLOW = 6,
    ML_BACKEND_STATUS_INVALID_DEVICE = 7,
    ML_BACKEND_STATUS_COPY_FAILED = 8,
    ML_BACKEND_STATUS_SYNCHRONIZATION_FAILED = 9,
    ML_BACKEND_STATUS_DEVICE_ERROR = 10
} ml_backend_status;

typedef enum {
    ML_BACKEND_PRECISION_FP32 = 1u << 0,
    ML_BACKEND_PRECISION_FP16 = 1u << 1,
    ML_BACKEND_PRECISION_BF16 = 1u << 2
} ml_backend_precision;

typedef enum {
    ML_BACKEND_MOCK_FAIL_ALLOCATION = 0,
    ML_BACKEND_MOCK_FAIL_HOST_TO_DEVICE = 1,
    ML_BACKEND_MOCK_FAIL_DEVICE_TO_HOST = 2,
    ML_BACKEND_MOCK_FAIL_SYNCHRONIZE = 3,
    ML_BACKEND_MOCK_FAIL_GEMM = 4,
    ML_BACKEND_MOCK_FAIL_EMBEDDING_LOOKUP = 5,
    ML_BACKEND_MOCK_FAIL_EMBEDDING_BACKWARD = 6,
    ML_BACKEND_MOCK_FAIL_LAYERNORM_FORWARD = 7,
    ML_BACKEND_MOCK_FAIL_LAYERNORM_BACKWARD = 8,
    ML_BACKEND_MOCK_FAIL_ATTENTION_FORWARD = 9,
    ML_BACKEND_MOCK_FAIL_ATTENTION_BACKWARD = 10,
    ML_BACKEND_MOCK_FAIL_RESIDUAL_ADD = 11,
    ML_BACKEND_MOCK_FAIL_RELU_FORWARD = 12,
    ML_BACKEND_MOCK_FAIL_RELU_BACKWARD = 13,
    ML_BACKEND_MOCK_FAIL_BIAS_ADD = 14
} ml_backend_mock_operation;

typedef struct {
    ml_backend_kind kind;
    int device_index;
    char name[ML_BACKEND_DEVICE_NAME_CAPACITY];
    size_t total_memory_bytes;
    int compute_capability_major;
    int compute_capability_minor;
    uint32_t precision_flags;
} ml_backend_device_info;

/*
 * Publicly sized C handle for this ABI revision. Its fields are private to the
 * backend implementation. Call ml_backend_empty before first use and do not
 * copy or move a live handle. CPU and mock handles own no external runtime
 * context; an optional accelerator may own context through _context.
 */
typedef struct {
    const void* _operations;
    void* _context;
    size_t _live_allocations;
    uint64_t _magic;
    int _device_index;
    int _kind;
    uint32_t _precision_flags;
    size_t _total_memory_bytes;
    int _compute_capability_major;
    int _compute_capability_minor;
    char _name[ML_BACKEND_DEVICE_NAME_CAPACITY];
    int _mock_fail_operation;
    size_t _mock_fail_occurrence;
    size_t _mock_operation_counts[15];
} ml_backend;

/*
 * A buffer is owned by exactly one live backend handle. Call
 * ml_device_buffer_empty before first use. Successful free returns the buffer
 * to the empty state; freeing an already-empty buffer is a safe no-op.
 */
typedef struct {
    void* _handle;
    size_t size_bytes;
    const ml_backend* _owner;
    uint64_t _magic;
} ml_device_buffer;

const char* ml_backend_status_to_string(ml_backend_status status);
ml_status ml_backend_status_to_ml_status(ml_backend_status status);

void ml_backend_empty(ml_backend* backend);
int ml_backend_is_empty(const ml_backend* backend);
int ml_backend_is_valid(const ml_backend* backend);

/*
 * Initialize an explicit backend and device. The destination must be empty.
 * Failure preserves it byte-for-byte. Requesting CUDA never falls back to CPU.
 */
ml_backend_status ml_backend_init(ml_backend* backend,
                                  ml_backend_kind kind,
                                  int device_index);

/*
 * Release a backend with no live buffers. Empty handles may be released
 * repeatedly. A live buffer makes release fail while preserving the backend.
 */
ml_backend_status ml_backend_free(ml_backend* backend);

/* Enumeration preserves caller outputs on every failure. */
ml_backend_status ml_backend_device_count(ml_backend_kind kind,
                                          size_t* out_count);
ml_backend_status ml_backend_device_info_at(ml_backend_kind kind,
                                            int device_index,
                                            ml_backend_device_info* out_info);
ml_backend_status ml_backend_identity(const ml_backend* backend,
                                      ml_backend_device_info* out_info);

ml_backend_status ml_backend_supports_precision(
    const ml_backend* backend,
    ml_backend_precision precision,
    int* out_supported);

/* Checked count * element-size calculation; zero count is valid. */
ml_backend_status ml_backend_buffer_size(size_t element_count,
                                         size_t element_size,
                                         size_t* out_size_bytes);

void ml_device_buffer_empty(ml_device_buffer* buffer);
int ml_device_buffer_is_empty(const ml_device_buffer* buffer);
int ml_device_buffer_is_valid(const ml_device_buffer* buffer);

/* Allocation requires an empty destination and nonzero size. */
ml_backend_status ml_device_buffer_alloc(ml_backend* backend,
                                         size_t size_bytes,
                                         ml_device_buffer* out_buffer);
ml_backend_status ml_device_buffer_free(ml_backend* backend,
                                        ml_device_buffer* buffer);

/*
 * Copies are bounds checked. Zero-byte copies are no-ops and accept a null
 * host pointer. Device-to-host failure preserves the host destination.
 */
ml_backend_status ml_backend_copy_to_device(
    ml_backend* backend,
    ml_device_buffer* destination,
    size_t destination_offset,
    const void* source,
    size_t size_bytes);
ml_backend_status ml_backend_copy_to_host(
    ml_backend* backend,
    void* destination,
    const ml_device_buffer* source,
    size_t source_offset,
    size_t size_bytes);

/* CPU synchronization is a successful no-op. */
ml_backend_status ml_backend_synchronize(ml_backend* backend);

/*
 * Row-major FP32 matrix multiplication: A[m x k] * B[k x n] -> C[m x n].
 * Dimensions must be nonzero and all checked byte sizes must fit size_t and
 * the supplied buffers. A, B, and C must belong to backend; C must not overlap
 * either input, including partial overlap. Inputs and results must be finite
 * FP32 values. Failure preserves C and its entire advertised capacity; success
 * changes only the required matrix prefix and is visible when the function
 * returns.
 */
ml_backend_status ml_backend_gemm_f32(
    ml_backend* backend,
    const ml_device_buffer* a,
    const ml_device_buffer* b,
    ml_device_buffer* c,
    size_t m,
    size_t n,
    size_t k);

/*
 * FP32 embedding gather for the byte-token reference model. table is
 * [table_rows x width], indices contains index_count uint8_t values, and out
 * is [index_count x width]. table_rows is in [1, 256]. Every input value must
 * be finite and every index must be in range. All buffers must belong to the
 * selected backend, and out must not alias either input. Failure preserves
 * out byte-for-byte; success is synchronized before return.
 */
ml_backend_status ml_backend_embedding_lookup_f32(
    ml_backend* backend,
    const ml_device_buffer* table,
    const ml_device_buffer* indices,
    ml_device_buffer* out,
    size_t table_rows,
    size_t width,
    size_t index_count);

/*
 * FP32 embedding scatter-add. d_table is both input and output and is updated
 * by d_table[indices[i], :] += d_out[i, :]. Repeated indices accumulate in
 * deterministic index order. Inputs and the final result must be finite.
 * d_table must not alias indices or d_out. Failure preserves d_table exactly;
 * success is synchronized before return.
 */
ml_backend_status ml_backend_embedding_backward_f32(
    ml_backend* backend,
    ml_device_buffer* d_table,
    const ml_device_buffer* indices,
    const ml_device_buffer* d_out,
    size_t table_rows,
    size_t width,
    size_t index_count);

/*
 * Row-wise FP32 LayerNorm for x [rows x columns] with feature vectors gamma
 * and beta [columns]. epsilon must be finite and positive. Inputs and every
 * result must be finite. out must not alias an input. Failure preserves out;
 * success is synchronized before return.
 */
ml_backend_status ml_backend_layernorm_f32(
    ml_backend* backend,
    const ml_device_buffer* x,
    const ml_device_buffer* gamma,
    const ml_device_buffer* beta,
    ml_device_buffer* out,
    size_t rows,
    size_t columns,
    float epsilon);

/*
 * Checked byte layout for ml_backend_layernorm_backward_f32's single packed
 * output: dx [rows x columns], then dgamma [columns], then dbeta [columns].
 * The three output pointers must be non-null and distinct. On success offsets
 * and total size are committed together. Failure preserves every caller
 * output.
 */
ml_backend_status ml_backend_layernorm_backward_layout(
    size_t rows,
    size_t columns,
    size_t* out_dgamma_offset_bytes,
    size_t* out_dbeta_offset_bytes,
    size_t* out_total_size_bytes);

/*
 * Row-wise FP32 LayerNorm backward. x, gamma, and dy are read-only; packed_out
 * uses the layout above and is overwritten transactionally on success. All
 * buffers must belong to backend and packed_out must not alias an input.
 * epsilon and finite-value requirements match the forward operation. Failure
 * preserves packed_out exactly; success is synchronized before return.
 */
ml_backend_status ml_backend_layernorm_backward_f32(
    ml_backend* backend,
    const ml_device_buffer* x,
    const ml_device_buffer* gamma,
    const ml_device_buffer* dy,
    ml_device_buffer* packed_out,
    size_t rows,
    size_t columns,
    float epsilon);

/*
 * Multi-head causal scaled-dot-product attention over head-major FP32 storage.
 * q, k, v, and out each contain
 *   [batch_size * n_heads * sequence_length, d_model / n_heads]
 * in row-major order, with row
 *   ((batch * n_heads + head) * sequence_length + position).
 * All dimensions must be positive and d_model must be exactly divisible by
 * n_heads.
 * Inputs must be finite and out must not overlap an input, including partial
 * overlap. Each batch/head is causally isolated. Failure preserves out and its
 * entire advertised capacity; success is synchronized before return.
 */
ml_backend_status ml_backend_causal_attention_f32(
    ml_backend* backend,
    const ml_device_buffer* q,
    const ml_device_buffer* k,
    const ml_device_buffer* v,
    ml_device_buffer* out,
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads);

/*
 * Checked packed layout for causal-attention backward: dQ, then dK, then dV,
 * each with the same head-major shape as the forward inputs. The three output
 * pointers must be non-null and distinct. Failure preserves them all.
 */
ml_backend_status ml_backend_causal_attention_backward_layout(
    size_t batch_size,
    size_t sequence_length,
    size_t d_model,
    size_t n_heads,
    size_t* out_dk_offset_bytes,
    size_t* out_dv_offset_bytes,
    size_t* out_total_size_bytes);

/*
 * Backward for ml_backend_causal_attention_f32. q, k, v, and d_out are
 * read-only head-major buffers. packed_out uses the layout above and must not
 * overlap any input, including partial overlap. All inputs and intermediates
 * must remain finite. The three gradients commit atomically through one packed
 * allocation; every failure preserves packed_out and its unused tail.
 */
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
    size_t n_heads);

/*
 * Elementwise FP32 residual add over a checked row-major matrix:
 *   out = left + right.
 * Inputs must be finite and may alias each other. out must not overlap either
 * input, including partial overlap. Every result must fit finite FP32. Failure
 * preserves out and its entire advertised capacity; success changes only the
 * required matrix prefix and is synchronized before return. This operation is
 * also the checked accumulation primitive for residual backward routing.
 */
ml_backend_status ml_backend_residual_add_f32(
    ml_backend* backend,
    const ml_device_buffer* left,
    const ml_device_buffer* right,
    ml_device_buffer* out,
    size_t rows,
    size_t columns);

/*
 * Elementwise FP32 ReLU over a checked row-major matrix. input must be finite
 * and out must not overlap it, including partial overlap. Failure preserves
 * out and its entire advertised capacity; success changes only the required
 * matrix prefix and is synchronized before return. At zero, ReLU returns zero.
 */
ml_backend_status ml_backend_relu_f32(
    ml_backend* backend,
    const ml_device_buffer* input,
    ml_device_buffer* out,
    size_t rows,
    size_t columns);

/*
 * ReLU backward from the finite pre-activation and finite upstream gradient:
 *   d_input = pre_activation > 0 ? d_out : 0.
 * The two inputs may alias each other. d_input must not overlap either input,
 * including partial overlap. Failure preserves d_input and its entire
 * advertised capacity; success changes only the required matrix prefix and is
 * synchronized before return. The derivative at zero is defined as zero.
 */
ml_backend_status ml_backend_relu_backward_f32(
    ml_backend* backend,
    const ml_device_buffer* pre_activation,
    const ml_device_buffer* d_out,
    ml_device_buffer* d_input,
    size_t rows,
    size_t columns);

/*
 * Row-wise FP32 bias addition over a checked matrix:
 *   out[row, column] = input[row, column] + bias[column].
 * Inputs must be finite and may alias each other. out must not overlap either
 * input, including partial overlap. Every result must fit finite FP32. Failure
 * preserves out and its entire advertised capacity; success changes only the
 * required matrix prefix and is synchronized before return.
 */
ml_backend_status ml_backend_bias_add_f32(
    ml_backend* backend,
    const ml_device_buffer* input,
    const ml_device_buffer* bias,
    ml_device_buffer* out,
    size_t rows,
    size_t columns);

/*
 * Deterministic mock fault seam. occurrence is one-based and counts only the
 * selected operation. Setting or resetting a fault does not affect buffers.
 */
ml_backend_status ml_backend_mock_set_fault(
    ml_backend* backend,
    ml_backend_mock_operation operation,
    size_t occurrence);
ml_backend_status ml_backend_mock_reset_faults(ml_backend* backend);

#ifdef __cplusplus
}
#endif

#endif
