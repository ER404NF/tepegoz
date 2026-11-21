#ifndef ML_BACKEND_INTERNAL_H
#define ML_BACKEND_INTERNAL_H

#include "ml_backend.h"

#define ML_BACKEND_MAGIC UINT64_C(0x54455a4241434b31)
#define ML_DEVICE_BUFFER_MAGIC UINT64_C(0x54455a4255464631)
#define ML_BACKEND_NO_MOCK_FAULT (-1)

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    ml_backend_status (*allocate)(ml_backend* backend,
                                  size_t size_bytes,
                                  void** out_handle);
    ml_backend_status (*release)(ml_backend* backend, void* handle);
    ml_backend_status (*copy_to_device)(ml_backend* backend,
                                        void* destination,
                                        size_t destination_offset,
                                        const void* source,
                                        size_t size_bytes);
    ml_backend_status (*copy_to_host)(ml_backend* backend,
                                      void* destination,
                                      const void* source,
                                      size_t source_offset,
                                      size_t size_bytes);
    ml_backend_status (*synchronize)(ml_backend* backend);
    ml_backend_status (*gemm_f32)(ml_backend* backend,
                                  const void* a,
                                  const void* b,
                                  ml_device_buffer* c,
                                  size_t m,
                                  size_t n,
                                  size_t k);
    ml_backend_status (*embedding_lookup_f32)(
        ml_backend* backend,
        const void* table,
        const void* indices,
        ml_device_buffer* out,
        size_t table_rows,
        size_t width,
        size_t index_count);
    ml_backend_status (*embedding_backward_f32)(
        ml_backend* backend,
        ml_device_buffer* d_table,
        const void* indices,
        const void* d_out,
        size_t table_rows,
        size_t width,
        size_t index_count);
    ml_backend_status (*layernorm_f32)(ml_backend* backend,
                                       const void* x,
                                       const void* gamma,
                                       const void* beta,
                                       ml_device_buffer* out,
                                       size_t rows,
                                       size_t columns,
                                       float epsilon);
    ml_backend_status (*layernorm_backward_f32)(
        ml_backend* backend,
        const void* x,
        const void* gamma,
        const void* dy,
        ml_device_buffer* packed_out,
        size_t rows,
        size_t columns,
        float epsilon);
    ml_backend_status (*causal_attention_f32)(
        ml_backend* backend,
        const void* q,
        const void* k,
        const void* v,
        ml_device_buffer* out,
        size_t batch_size,
        size_t sequence_length,
        size_t d_model,
        size_t n_heads);
    ml_backend_status (*causal_attention_backward_f32)(
        ml_backend* backend,
        const void* q,
        const void* k,
        const void* v,
        const void* d_out,
        ml_device_buffer* packed_out,
        size_t batch_size,
        size_t sequence_length,
        size_t d_model,
        size_t n_heads);
    ml_backend_status (*residual_add_f32)(
        ml_backend* backend,
        const void* left,
        const void* right,
        ml_device_buffer* out,
        size_t rows,
        size_t columns);
    ml_backend_status (*relu_f32)(
        ml_backend* backend,
        const void* input,
        ml_device_buffer* out,
        size_t rows,
        size_t columns);
    ml_backend_status (*relu_backward_f32)(
        ml_backend* backend,
        const void* pre_activation,
        const void* d_out,
        ml_device_buffer* d_input,
        size_t rows,
        size_t columns);
    ml_backend_status (*bias_add_f32)(
        ml_backend* backend,
        const void* input,
        const void* bias,
        ml_device_buffer* out,
        size_t rows,
        size_t columns);
    void (*destroy)(ml_backend* backend);
} ml_backend_operations;

ml_backend_status ml_backend_cuda_device_count(size_t* out_count);
ml_backend_status ml_backend_cuda_device_info(
    int device_index,
    ml_backend_device_info* out_info);
ml_backend_status ml_backend_cuda_init(ml_backend* staged_backend,
                                       int device_index);
ml_backend_status ml_backend_cuda_test_fail_next_gemm(ml_backend* backend);
ml_backend_status ml_backend_cuda_test_fail_next_model_operation(
    ml_backend* backend,
    ml_backend_mock_operation operation);
ml_backend_status ml_backend_cuda_test_fail_next_temporary_allocation(
    ml_backend* backend,
    size_t occurrence);

#ifdef __cplusplus
}
#endif

#endif
