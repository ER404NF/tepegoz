#include "ml_backend.h"
#include "ml_backend_internal.h"
#include "top_tensor.h"

#include <float.h>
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

static int test_cuda_attention_operations(void) {
    float q_values[12] = {
        1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f,
        0.5f, 1.0f, 1.0f, -0.5f, 0.25f, 0.75f
    };
    float k_values[12] = {
        1.0f, 0.0f, 0.0f, 1.0f, 1.0f, -1.0f,
        1.0f, 0.5f, -0.5f, 1.0f, 0.75f, -0.25f
    };
    float v_values[12] = {
        2.0f, 1.0f, 4.0f, 3.0f, 6.0f, 5.0f,
        -1.0f, 2.0f, 3.0f, -2.0f, 0.5f, 4.0f
    };
    float d_out_values[12] = {
        0.5f, -1.0f, 1.0f, 0.25f, -0.5f, 2.0f,
        1.5f, -0.25f, 0.75f, 1.25f, -1.0f, 0.5f
    };
    const float sentinel_output[14] = {
        -101.0f, -102.0f, -103.0f, -104.0f, -105.0f, -106.0f,
        -107.0f, -108.0f, -109.0f, -110.0f, -111.0f, -112.0f,
        -113.0f, -114.0f
    };
    float sentinel_packed[38];
    float cpu_forward[14];
    float gpu_forward[14];
    float mutated_forward[14];
    float cpu_backward[38];
    float gpu_backward[38];
    size_t index;
    ml_backend cpu;
    ml_backend gpu;
    ml_device_buffer cpu_q;
    ml_device_buffer cpu_k;
    ml_device_buffer cpu_v;
    ml_device_buffer cpu_d_out;
    ml_device_buffer cpu_out;
    ml_device_buffer cpu_packed;
    ml_device_buffer gpu_q;
    ml_device_buffer gpu_k;
    ml_device_buffer gpu_v;
    ml_device_buffer gpu_d_out;
    ml_device_buffer gpu_out;
    ml_device_buffer gpu_packed;

    for (index = 0u; index < 38u; ++index)
        sentinel_packed[index] = -201.0f - (float)index;
    ml_backend_empty(&cpu);
    ml_backend_empty(&gpu);
    CHECK(ml_backend_init(&cpu, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&gpu, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&cpu, q_values, sizeof(q_values), &cpu_q));
    CHECK(allocate_values(&cpu, k_values, sizeof(k_values), &cpu_k));
    CHECK(allocate_values(&cpu, v_values, sizeof(v_values), &cpu_v));
    CHECK(allocate_values(&cpu, d_out_values, sizeof(d_out_values), &cpu_d_out));
    CHECK(allocate_values(&cpu, sentinel_output, sizeof(sentinel_output), &cpu_out));
    CHECK(allocate_values(&cpu, sentinel_packed, sizeof(sentinel_packed),
                          &cpu_packed));
    CHECK(allocate_values(&gpu, q_values, sizeof(q_values), &gpu_q));
    CHECK(allocate_values(&gpu, k_values, sizeof(k_values), &gpu_k));
    CHECK(allocate_values(&gpu, v_values, sizeof(v_values), &gpu_v));
    CHECK(allocate_values(&gpu, d_out_values, sizeof(d_out_values), &gpu_d_out));
    CHECK(allocate_values(&gpu, sentinel_output, sizeof(sentinel_output), &gpu_out));
    CHECK(allocate_values(&gpu, sentinel_packed, sizeof(sentinel_packed),
                          &gpu_packed));

    CHECK(ml_backend_causal_attention_f32(&cpu,
                                           &cpu_q,
                                           &cpu_k,
                                           &cpu_v,
                                           &cpu_out,
                                           1u,
                                           3u,
                                           4u,
                                           2u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&gpu,
                                           &gpu_q,
                                           &gpu_k,
                                           &gpu_v,
                                           &gpu_out,
                                           1u,
                                           3u,
                                           4u,
                                           2u) == ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&cpu, cpu_forward, sizeof(cpu_forward), &cpu_out));
    CHECK(copy_to_host(&gpu, gpu_forward, sizeof(gpu_forward), &gpu_out));
    CHECK(compare_values(gpu_forward, cpu_forward, 12u));
    CHECK(gpu_forward[12] == sentinel_output[12] &&
          gpu_forward[13] == sentinel_output[13]);

    k_values[4] = 100.0f;
    k_values[5] = -100.0f;
    v_values[4] = 1000.0f;
    v_values[5] = -1000.0f;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_k, 0u, k_values,
                                    sizeof(k_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_v, 0u, v_values,
                                    sizeof(v_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&gpu,
                                           &gpu_q,
                                           &gpu_k,
                                           &gpu_v,
                                           &gpu_out,
                                           1u,
                                           3u,
                                           4u,
                                           2u) == ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&gpu, mutated_forward, sizeof(mutated_forward), &gpu_out));
    CHECK(memcmp(mutated_forward, gpu_forward, 4u * sizeof(float)) == 0);
    CHECK(memcmp(mutated_forward + 6u, gpu_forward + 6u,
                 6u * sizeof(float)) == 0);
    CHECK(mutated_forward[4] != gpu_forward[4] ||
          mutated_forward[5] != gpu_forward[5]);
    k_values[4] = 1.0f;
    k_values[5] = -1.0f;
    v_values[4] = 6.0f;
    v_values[5] = 5.0f;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_k, 0u, k_values,
                                    sizeof(k_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_v, 0u, v_values,
                                    sizeof(v_values)) == ML_BACKEND_STATUS_OK);

    CHECK(ml_backend_causal_attention_backward_f32(
              &cpu, &cpu_q, &cpu_k, &cpu_v, &cpu_d_out, &cpu_packed,
              1u, 3u, 4u, 2u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(
              &gpu, &gpu_q, &gpu_k, &gpu_v, &gpu_d_out, &gpu_packed,
              1u, 3u, 4u, 2u) == ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&cpu, cpu_backward, sizeof(cpu_backward), &cpu_packed));
    CHECK(copy_to_host(&gpu, gpu_backward, sizeof(gpu_backward), &gpu_packed));
    CHECK(compare_values(gpu_backward, cpu_backward, 36u));
    CHECK(gpu_backward[36] == sentinel_packed[36] &&
          gpu_backward[37] == sentinel_packed[37]);

    CHECK(ml_backend_copy_to_device(&gpu, &gpu_out, 0u, sentinel_output,
                                    sizeof(sentinel_output)) ==
          ML_BACKEND_STATUS_OK);
    q_values[0] = FLT_MAX;
    k_values[0] = FLT_MAX;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_q, 0u, q_values,
                                    sizeof(q_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_k, 0u, k_values,
                                    sizeof(k_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&gpu,
                                           &gpu_q,
                                           &gpu_k,
                                           &gpu_v,
                                           &gpu_out,
                                           1u,
                                           3u,
                                           4u,
                                           2u) == ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(copy_to_host(&gpu, gpu_forward, sizeof(gpu_forward), &gpu_out));
    CHECK(memcmp(gpu_forward, sentinel_output, sizeof(sentinel_output)) == 0);
    q_values[0] = 1.0f;
    k_values[0] = 1.0f;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_q, 0u, q_values,
                                    sizeof(q_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_k, 0u, k_values,
                                    sizeof(k_values)) == ML_BACKEND_STATUS_OK);

    CHECK(ml_backend_cuda_test_fail_next_temporary_allocation(&gpu, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&gpu,
                                           &gpu_q,
                                           &gpu_k,
                                           &gpu_v,
                                           &gpu_out,
                                           1u,
                                           3u,
                                           4u,
                                           2u) == ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(copy_to_host(&gpu, gpu_forward, sizeof(gpu_forward), &gpu_out));
    CHECK(memcmp(gpu_forward, sentinel_output, sizeof(sentinel_output)) == 0);
    CHECK(ml_backend_cuda_test_fail_next_model_operation(
              &gpu, ML_BACKEND_MOCK_FAIL_ATTENTION_FORWARD) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&gpu,
                                           &gpu_q,
                                           &gpu_k,
                                           &gpu_v,
                                           &gpu_out,
                                           1u,
                                           3u,
                                           4u,
                                           2u) == ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(copy_to_host(&gpu, gpu_forward, sizeof(gpu_forward), &gpu_out));
    CHECK(memcmp(gpu_forward, sentinel_output, sizeof(sentinel_output)) == 0);
    CHECK(ml_backend_causal_attention_f32(&gpu,
                                           &gpu_q,
                                           &gpu_k,
                                           &gpu_v,
                                           &gpu_out,
                                           1u,
                                           3u,
                                           4u,
                                           2u) == ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&gpu, gpu_forward, sizeof(gpu_forward), &gpu_out));
    CHECK(compare_values(gpu_forward, cpu_forward, 12u));
    CHECK(gpu_forward[12] == sentinel_output[12] &&
          gpu_forward[13] == sentinel_output[13]);

    d_out_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_d_out, 0u, d_out_values,
                                    sizeof(d_out_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_packed, 0u, sentinel_packed,
                                    sizeof(sentinel_packed)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(
              &gpu, &gpu_q, &gpu_k, &gpu_v, &gpu_d_out, &gpu_packed,
              1u, 3u, 4u, 2u) == ML_BACKEND_STATUS_INVALID_STATE);
    d_out_values[0] = 0.5f;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_d_out, 0u, d_out_values,
                                    sizeof(d_out_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_cuda_test_fail_next_temporary_allocation(&gpu, 4u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(
              &gpu, &gpu_q, &gpu_k, &gpu_v, &gpu_d_out, &gpu_packed,
              1u, 3u, 4u, 2u) == ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_cuda_test_fail_next_model_operation(
              &gpu, ML_BACKEND_MOCK_FAIL_ATTENTION_BACKWARD) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(
              &gpu, &gpu_q, &gpu_k, &gpu_v, &gpu_d_out, &gpu_packed,
              1u, 3u, 4u, 2u) == ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(copy_to_host(&gpu, gpu_backward, sizeof(gpu_backward), &gpu_packed));
    CHECK(memcmp(gpu_backward, sentinel_packed, sizeof(sentinel_packed)) == 0);
    CHECK(ml_backend_causal_attention_backward_f32(
              &gpu, &gpu_q, &gpu_k, &gpu_v, &gpu_d_out, &gpu_packed,
              1u, 3u, 4u, 2u) == ML_BACKEND_STATUS_OK);

    CHECK(ml_device_buffer_free(&gpu, &gpu_packed) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_d_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_v) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_k) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_q) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_packed) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_d_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_v) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_k) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_q) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&gpu) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&cpu) == ML_BACKEND_STATUS_OK);
    (void)puts("CUDA FP32 CAUSAL ATTENTION: PASS");
    return 1;
}

static int test_cuda_residual_operations(void) {
    float left_values[6] = {1.0f, -2.0f, 3.0f, 4.0f, 5.0f, -6.0f};
    const float right_values[6] = {0.5f, 2.0f, -3.0f, -1.0f, 0.25f, 6.0f};
    const float sentinel[8] = {
        -301.0f, -302.0f, -303.0f, -304.0f,
        -305.0f, -306.0f, -307.0f, -308.0f
    };
    float cpu_values[8];
    float gpu_values[8];
    ml_backend cpu;
    ml_backend gpu;
    ml_device_buffer cpu_left;
    ml_device_buffer cpu_right;
    ml_device_buffer cpu_out;
    ml_device_buffer gpu_left;
    ml_device_buffer gpu_right;
    ml_device_buffer gpu_out;

    ml_backend_empty(&cpu);
    ml_backend_empty(&gpu);
    CHECK(ml_backend_init(&cpu, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&gpu, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&cpu, left_values, sizeof(left_values), &cpu_left));
    CHECK(allocate_values(&cpu, right_values, sizeof(right_values), &cpu_right));
    CHECK(allocate_values(&cpu, sentinel, sizeof(sentinel), &cpu_out));
    CHECK(allocate_values(&gpu, left_values, sizeof(left_values), &gpu_left));
    CHECK(allocate_values(&gpu, right_values, sizeof(right_values), &gpu_right));
    CHECK(allocate_values(&gpu, sentinel, sizeof(sentinel), &gpu_out));

    CHECK(ml_backend_residual_add_f32(
              &cpu, &cpu_left, &cpu_right, &cpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &gpu, &gpu_left, &gpu_right, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&cpu, cpu_values, sizeof(cpu_values), &cpu_out));
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(compare_values(gpu_values, cpu_values, 6u));
    CHECK(gpu_values[6] == sentinel[6] && gpu_values[7] == sentinel[7]);

    CHECK(ml_backend_copy_to_device(&gpu, &gpu_out, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    left_values[0] = FLT_MAX;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_left, 0u, left_values,
                                    sizeof(left_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &gpu, &gpu_left, &gpu_left, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    left_values[0] = 1.0f;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_left, 0u, left_values,
                                    sizeof(left_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_cuda_test_fail_next_temporary_allocation(&gpu, 2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &gpu, &gpu_left, &gpu_right, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_cuda_test_fail_next_model_operation(
              &gpu, ML_BACKEND_MOCK_FAIL_RESIDUAL_ADD) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &gpu, &gpu_left, &gpu_right, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(memcmp(gpu_values, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_residual_add_f32(
              &gpu, &gpu_left, &gpu_right, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(compare_values(gpu_values, cpu_values, 6u));
    CHECK(gpu_values[6] == sentinel[6] && gpu_values[7] == sentinel[7]);

    CHECK(ml_device_buffer_free(&gpu, &gpu_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_right) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_left) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_right) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_left) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&gpu) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&cpu) == ML_BACKEND_STATUS_OK);
    (void)puts("CUDA FP32 RESIDUAL ADD: PASS");
    return 1;
}

static int test_cuda_relu_operations(void) {
    float input_values[6] = {-2.0f, -0.0f, 0.0f, 3.0f, -4.0f, 5.0f};
    const float upstream_values[6] = {7.0f, 8.0f, 9.0f, -2.0f, 3.0f, 0.5f};
    const float sentinel[8] = {
        -401.0f, -402.0f, -403.0f, -404.0f,
        -405.0f, -406.0f, -407.0f, -408.0f
    };
    float cpu_values[8];
    float gpu_values[8];
    ml_backend cpu;
    ml_backend gpu;
    ml_device_buffer cpu_input;
    ml_device_buffer cpu_upstream;
    ml_device_buffer cpu_out;
    ml_device_buffer gpu_input;
    ml_device_buffer gpu_upstream;
    ml_device_buffer gpu_out;

    ml_backend_empty(&cpu);
    ml_backend_empty(&gpu);
    CHECK(ml_backend_init(&cpu, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&gpu, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&cpu, input_values, sizeof(input_values), &cpu_input));
    CHECK(allocate_values(&cpu, upstream_values,
                          sizeof(upstream_values), &cpu_upstream));
    CHECK(allocate_values(&cpu, sentinel, sizeof(sentinel), &cpu_out));
    CHECK(allocate_values(&gpu, input_values, sizeof(input_values), &gpu_input));
    CHECK(allocate_values(&gpu, upstream_values,
                          sizeof(upstream_values), &gpu_upstream));
    CHECK(allocate_values(&gpu, sentinel, sizeof(sentinel), &gpu_out));

    CHECK(ml_backend_relu_f32(&cpu, &cpu_input, &cpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_f32(&gpu, &gpu_input, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&cpu, cpu_values, sizeof(cpu_values), &cpu_out));
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(memcmp(gpu_values, cpu_values, sizeof(cpu_values)) == 0);
    CHECK(gpu_values[6] == sentinel[6] && gpu_values[7] == sentinel[7]);

    CHECK(ml_backend_copy_to_device(&cpu, &cpu_out, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_out, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_backward_f32(
              &cpu, &cpu_input, &cpu_upstream, &cpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_backward_f32(
              &gpu, &gpu_input, &gpu_upstream, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&cpu, cpu_values, sizeof(cpu_values), &cpu_out));
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(memcmp(gpu_values, cpu_values, sizeof(cpu_values)) == 0);
    CHECK(gpu_values[6] == sentinel[6] && gpu_values[7] == sentinel[7]);

    CHECK(ml_backend_copy_to_device(&gpu, &gpu_out, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    input_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_f32(&gpu, &gpu_input, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    input_values[0] = -2.0f;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    input_values[0] = INFINITY;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_backward_f32(
              &gpu, &gpu_input, &gpu_upstream, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    input_values[0] = -2.0f;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_cuda_test_fail_next_temporary_allocation(&gpu, 2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_f32(&gpu, &gpu_input, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_cuda_test_fail_next_model_operation(
              &gpu, ML_BACKEND_MOCK_FAIL_RELU_FORWARD) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_f32(&gpu, &gpu_input, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(ml_backend_cuda_test_fail_next_model_operation(
              &gpu, ML_BACKEND_MOCK_FAIL_RELU_BACKWARD) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_backward_f32(
              &gpu, &gpu_input, &gpu_upstream, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(memcmp(gpu_values, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_relu_f32(&gpu, &gpu_input, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(gpu_values[0] == 0.0f && gpu_values[1] == 0.0f &&
          gpu_values[2] == 0.0f && gpu_values[3] == 3.0f &&
          gpu_values[4] == 0.0f && gpu_values[5] == 5.0f);
    CHECK(gpu_values[6] == sentinel[6] && gpu_values[7] == sentinel[7]);

    CHECK(ml_device_buffer_free(&gpu, &gpu_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_upstream) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_input) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_upstream) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_input) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&gpu) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&cpu) == ML_BACKEND_STATUS_OK);
    (void)puts("CUDA FP32 RELU FORWARD/BACKWARD: PASS");
    return 1;
}

static int test_cuda_bias_add_operations(void) {
    float input_values[6] = {1.0f, -2.0f, 3.0f, 4.0f, 5.0f, -6.0f};
    float bias_values[3] = {0.5f, 2.0f, -3.0f};
    const float sentinel[8] = {
        -501.0f, -502.0f, -503.0f, -504.0f,
        -505.0f, -506.0f, -507.0f, -508.0f
    };
    float cpu_values[8];
    float gpu_values[8];
    ml_backend cpu;
    ml_backend gpu;
    ml_device_buffer cpu_input;
    ml_device_buffer cpu_bias;
    ml_device_buffer cpu_out;
    ml_device_buffer gpu_input;
    ml_device_buffer gpu_bias;
    ml_device_buffer gpu_out;

    ml_backend_empty(&cpu);
    ml_backend_empty(&gpu);
    CHECK(ml_backend_init(&cpu, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&gpu, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&cpu, input_values, sizeof(input_values), &cpu_input));
    CHECK(allocate_values(&cpu, bias_values, sizeof(bias_values), &cpu_bias));
    CHECK(allocate_values(&cpu, sentinel, sizeof(sentinel), &cpu_out));
    CHECK(allocate_values(&gpu, input_values, sizeof(input_values), &gpu_input));
    CHECK(allocate_values(&gpu, bias_values, sizeof(bias_values), &gpu_bias));
    CHECK(allocate_values(&gpu, sentinel, sizeof(sentinel), &gpu_out));
    CHECK(ml_backend_bias_add_f32(
              &cpu, &cpu_input, &cpu_bias, &cpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_bias_add_f32(
              &gpu, &gpu_input, &gpu_bias, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(copy_to_host(&cpu, cpu_values, sizeof(cpu_values), &cpu_out));
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(memcmp(gpu_values, cpu_values, sizeof(cpu_values)) == 0);

    CHECK(ml_backend_copy_to_device(&gpu, &gpu_out, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    input_values[0] = FLT_MAX;
    bias_values[0] = FLT_MAX;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_bias, 0u, bias_values,
                                    sizeof(bias_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_bias_add_f32(
              &gpu, &gpu_input, &gpu_bias, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    input_values[0] = 1.0f;
    bias_values[0] = 0.5f;
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu, &gpu_bias, 0u, bias_values,
                                    sizeof(bias_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_cuda_test_fail_next_temporary_allocation(&gpu, 2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_bias_add_f32(
              &gpu, &gpu_input, &gpu_bias, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_cuda_test_fail_next_model_operation(
              &gpu, ML_BACKEND_MOCK_FAIL_BIAS_ADD) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_bias_add_f32(
              &gpu, &gpu_input, &gpu_bias, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(copy_to_host(&gpu, gpu_values, sizeof(gpu_values), &gpu_out));
    CHECK(memcmp(gpu_values, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_bias_add_f32(
              &gpu, &gpu_input, &gpu_bias, &gpu_out, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);

    CHECK(ml_device_buffer_free(&gpu, &gpu_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_bias) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_input) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_bias) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_input) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&gpu) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&cpu) == ML_BACKEND_STATUS_OK);
    (void)puts("CUDA FP32 BIAS ADD: PASS");
    return 1;
}

int main(void) {
    if (!test_cuda_model_operations() ||
        !test_cuda_attention_operations() ||
        !test_cuda_residual_operations() ||
        !test_cuda_relu_operations() ||
        !test_cuda_bias_add_operations()) return 1;
    (void)puts("SC1 PHYSICAL CUDA MODEL OPERATIONS RESULT: PASS");
    return 0;
}
