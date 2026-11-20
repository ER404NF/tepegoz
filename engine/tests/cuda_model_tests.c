#include "ml_backend.h"
#include "ml_backend_internal.h"
#include "top_tensor.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            (void)fprintf(stderr,                                            \
                          "CUDA model test failed at %s:%d: %s\n",        \
                          __FILE__,                                          \
                          __LINE__,                                          \
                          #condition);                                       \
            return 0;                                                        \
        }                                                                    \
    } while (0)

static const float k_model_absolute_tolerance = 2.0e-5f;
static const float k_model_relative_tolerance = 2.0e-5f;

static int nearly_equal(float actual, float expected) {
    return fabsf(actual - expected) <=
           k_model_absolute_tolerance +
               k_model_relative_tolerance * fabsf(expected);
}

static int allocate_values(ml_backend* backend,
                           const void* values,
                           size_t size_bytes,
                           ml_device_buffer* out) {
    ml_device_buffer_empty(out);
    CHECK(ml_device_buffer_alloc(backend, size_bytes, out) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(backend,
                                    out,
                                    0u,
                                    values,
                                    size_bytes) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int copy_to_host(ml_backend* backend,
                        void* destination,
                        size_t size_bytes,
                        const ml_device_buffer* source) {
    CHECK(ml_backend_copy_to_host(backend,
                                  destination,
                                  source,
                                  0u,
                                  size_bytes) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int compare_values(const float* actual,
                          const float* expected,
                          size_t count) {
    size_t index;
    for (index = 0u; index < count; ++index)
        CHECK(nearly_equal(actual[index], expected[index]));
    return 1;
}

static int test_cuda_model_operations(void) {
    float table_values[12] = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
        10.0f, 11.0f, 12.0f
    };
    const uint8_t indices_values[3] = {2u, 0u, 2u};
    const uint8_t bad_indices_values[3] = {2u, 4u, 0u};
    const float d_out_values[9] = {
        0.5f, 1.0f, -1.0f,
        2.0f, -2.0f, 3.0f,
        1.5f, -0.5f, 2.0f
    };
    const float x_values[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float gamma_values[3] = {1.5f, -0.5f, 2.0f};
    const float beta_values[3] = {0.25f, 1.0f, -1.0f};
    const float dy_values[6] = {0.5f, -1.0f, 2.0f,
                                -0.25f, 0.75f, 1.25f};
    const float sentinel[12] = {
        -41.0f, -42.0f, -43.0f, -44.0f, -45.0f, -46.0f,
        -47.0f, -48.0f, -49.0f, -50.0f, -51.0f, -52.0f
    };
    float embedding_oracle[9];
    float d_table_oracle[12];
    float layernorm_oracle[6];
    float dx_oracle[6];
    float dgamma_oracle[3];
    float dbeta_oracle[3];
    float packed_oracle[12];
    float result[12];
    size_t dgamma_offset;
    size_t dbeta_offset;
    size_t packed_bytes;
    ml_backend gpu;
    ml_device_buffer table;
    ml_device_buffer indices;
    ml_device_buffer bad_indices;
    ml_device_buffer d_out;
    ml_device_buffer x;
    ml_device_buffer gamma;
    ml_device_buffer beta;
    ml_device_buffer dy;
    ml_device_buffer output;
    mat_t table_view = {table_values, 4, 3};
    mat_t embedding_view = {embedding_oracle, 3, 3};
    mat_t d_table_view = {d_table_oracle, 4, 3};
    mat_t d_out_view = {(float*)d_out_values, 3, 3};
    mat_t x_view = {(float*)x_values, 2, 3};
    mat_t layernorm_view = {layernorm_oracle, 2, 3};
    mat_t dx_view = {dx_oracle, 2, 3};
    mat_t dy_view = {(float*)dy_values, 2, 3};

    CHECK(mat_embedding_lookup(embedding_view,
                               table_view,
                               indices_values,
                               3u) == ML_STATUS_OK);
    memcpy(d_table_oracle, table_values, sizeof(d_table_oracle));
    CHECK(mat_embedding_backward(d_table_view,
                                 indices_values,
                                 3u,
                                 d_out_view) == ML_STATUS_OK);
    CHECK(mat_layernorm_rowwise(layernorm_view,
                                x_view,
                                gamma_values,
                                beta_values,
                                1.0e-5f) == ML_STATUS_OK);
    CHECK(mat_layernorm_rowwise_backward(dx_view,
                                         dgamma_oracle,
                                         dbeta_oracle,
                                         x_view,
                                         gamma_values,
                                         dy_view,
                                         1.0e-5f) == ML_STATUS_OK);
    CHECK(ml_backend_layernorm_backward_layout(2u,
                                                3u,
                                                &dgamma_offset,
                                                &dbeta_offset,
                                                &packed_bytes) ==
          ML_BACKEND_STATUS_OK);
    memcpy(packed_oracle, dx_oracle, sizeof(dx_oracle));
    memcpy((unsigned char*)packed_oracle + dgamma_offset,
           dgamma_oracle,
           sizeof(dgamma_oracle));
    memcpy((unsigned char*)packed_oracle + dbeta_offset,
           dbeta_oracle,
           sizeof(dbeta_oracle));

    ml_backend_empty(&gpu);
    CHECK(ml_backend_init(&gpu, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&gpu, table_values, sizeof(table_values), &table));
    CHECK(allocate_values(&gpu, indices_values, sizeof(indices_values), &indices));
    CHECK(allocate_values(&gpu,
                          bad_indices_values,
                          sizeof(bad_indices_values),
                          &bad_indices));
    CHECK(allocate_values(&gpu, d_out_values, sizeof(d_out_values), &d_out));
    CHECK(allocate_values(&gpu, x_values, sizeof(x_values), &x));
    CHECK(allocate_values(&gpu, gamma_values, sizeof(gamma_values), &gamma));
    CHECK(allocate_values(&gpu, beta_values, sizeof(beta_values), &beta));
    CHECK(allocate_values(&gpu, dy_values, sizeof(dy_values), &dy));
    CHECK(allocate_values(&gpu, sentinel, sizeof(sentinel), &output));

    CHECK(ml_backend_embedding_lookup_f32(&gpu,
                                          &table,
                                          &indices,
                                          &output,
                                          4u,
                                          3u,
                                          3u) == ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&gpu, result, sizeof(result), &output));
    CHECK(compare_values(result, embedding_oracle, 9u));
    CHECK(result[9] == sentinel[9] && result[10] == sentinel[10] &&
          result[11] == sentinel[11]);

    CHECK(ml_backend_embedding_backward_f32(&gpu,
                                            &table,
                                            &indices,
                                            &d_out,
                                            4u,
                                            3u,
                                            3u) == ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&gpu, result, sizeof(d_table_oracle), &table));
    CHECK(compare_values(result, d_table_oracle, 12u));

    CHECK(ml_backend_layernorm_f32(&gpu,
                                   &x,
                                   &gamma,
                                   &beta,
                                   &output,
                                   2u,
                                   3u,
                                   1.0e-5f) == ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&gpu, result, sizeof(layernorm_oracle), &output));
    CHECK(compare_values(result, layernorm_oracle, 6u));

    CHECK(ml_backend_layernorm_backward_f32(&gpu,
                                            &x,
                                            &gamma,
                                            &dy,
                                            &output,
                                            2u,
                                            3u,
                                            1.0e-5f) == ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&gpu, result, packed_bytes, &output));
    CHECK(compare_values(result, packed_oracle, 12u));

    CHECK(ml_backend_copy_to_device(&gpu,
                                    &output,
                                    0u,
                                    sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_embedding_lookup_f32(&gpu,
                                          &table,
                                          &bad_indices,
                                          &output,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(copy_to_host(&gpu, result, sizeof(sentinel), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);

    table_values[11] = NAN;
    CHECK(ml_backend_copy_to_device(&gpu,
                                    &table,
                                    0u,
                                    table_values,
                                    sizeof(table_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_embedding_lookup_f32(&gpu,
                                          &table,
                                          &indices,
                                          &output,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(copy_to_host(&gpu, result, sizeof(sentinel), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_embedding_lookup_f32(&gpu,
                                          &table,
                                          &bad_indices,
                                          &output,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(copy_to_host(&gpu, result, sizeof(sentinel), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);
    table_values[11] = 12.0f;
    CHECK(ml_backend_copy_to_device(&gpu,
                                    &table,
                                    0u,
                                    table_values,
                                    sizeof(table_values)) ==
          ML_BACKEND_STATUS_OK);

    CHECK(ml_backend_cuda_test_fail_next_temporary_allocation(&gpu, 2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_embedding_lookup_f32(&gpu,
                                          &table,
                                          &indices,
                                          &output,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(copy_to_host(&gpu, result, sizeof(sentinel), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);

    CHECK(ml_backend_cuda_test_fail_next_model_operation(
              &gpu, ML_BACKEND_MOCK_FAIL_LAYERNORM_BACKWARD) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_layernorm_backward_f32(&gpu,
                                            &x,
                                            &gamma,
                                            &dy,
                                            &output,
                                            2u,
                                            3u,
                                            1.0e-5f) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(copy_to_host(&gpu, result, sizeof(sentinel), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_layernorm_backward_f32(&gpu,
                                            &x,
                                            &gamma,
                                            &dy,
                                            &output,
                                            2u,
                                            3u,
                                            1.0e-5f) == ML_BACKEND_STATUS_OK);

    CHECK(ml_device_buffer_free(&gpu, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &dy) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &beta) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gamma) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &x) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &d_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &bad_indices) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &indices) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &table) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&gpu) == ML_BACKEND_STATUS_OK);
    (void)printf("CUDA FP32 EMBEDDING/LAYERNORM: PASS; abs_tol=%g rel_tol=%g\n",
                 (double)k_model_absolute_tolerance,
                 (double)k_model_relative_tolerance);
    return 1;
}

int main(void) {
    if (!test_cuda_model_operations()) return 1;
    (void)puts("SC1 PHYSICAL CUDA MODEL OPERATIONS RESULT: PASS");
    return 0;
}
