#include "ml_backend.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            (void)fprintf(stderr,                                            \
                          "backend model test failed at %s:%d: %s\n",     \
                          __FILE__,                                          \
                          __LINE__,                                          \
                          #condition);                                       \
            return 0;                                                        \
        }                                                                    \
    } while (0)

static int nearly_equal(float actual, float expected) {
    const float difference = fabsf(actual - expected);
    return difference <= 2.0e-5f + 2.0e-5f * fabsf(expected);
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

static int read_values(ml_backend* backend,
                       void* values,
                       size_t size_bytes,
                       const ml_device_buffer* source) {
    CHECK(ml_backend_copy_to_host(backend,
                                  values,
                                  source,
                                  0u,
                                  size_bytes) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_known_answers(ml_backend_kind kind) {
    const float table_values[12] = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
        10.0f, 11.0f, 12.0f
    };
    const uint8_t indices_values[3] = {2u, 0u, 2u};
    const float embedding_expected[9] = {
        7.0f, 8.0f, 9.0f,
        1.0f, 2.0f, 3.0f,
        7.0f, 8.0f, 9.0f
    };
    const float d_out_values[9] = {
        0.5f, 1.0f, -1.0f,
        2.0f, -2.0f, 3.0f,
        1.5f, -0.5f, 2.0f
    };
    const float d_table_expected[12] = {
        3.0f, 0.0f, 6.0f,
        4.0f, 5.0f, 6.0f,
        9.0f, 8.5f, 10.0f,
        10.0f, 11.0f, 12.0f
    };
    const float x_values[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float gamma_values[3] = {1.5f, -0.5f, 2.0f};
    const float beta_values[3] = {0.25f, 1.0f, -1.0f};
    const float dy_values[6] = {0.5f, -1.0f, 2.0f,
                                -0.25f, 0.75f, 1.25f};
    const float layernorm_expected[6] = {
        -1.5871035f, 1.0f, 1.4494714f,
        -1.5871035f, 1.0f, 1.4494714f
    };
    const float backward_expected[12] = {
        0.76542995f, -1.53091961f, 0.76548966f,
        0.58682611f, -1.17370503f, 0.58687892f,
        -0.30618392f, 0.0f, 3.98039098f,
        0.25f, -0.25f, 3.25f
    };
    const float sentinel[12] = {
        -21.0f, -22.0f, -23.0f, -24.0f, -25.0f, -26.0f,
        -27.0f, -28.0f, -29.0f, -30.0f, -31.0f, -32.0f
    };
    float result[12];
    ml_backend backend;
    ml_device_buffer table;
    ml_device_buffer indices;
    ml_device_buffer d_out;
    ml_device_buffer x;
    ml_device_buffer gamma;
    ml_device_buffer beta;
    ml_device_buffer dy;
    ml_device_buffer output;
    size_t dgamma_offset;
    size_t dbeta_offset;
    size_t packed_bytes;
    size_t index;

    ml_backend_empty(&backend);
    CHECK(ml_backend_init(&backend, kind, 0) == ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, table_values, sizeof(table_values), &table));
    CHECK(allocate_values(&backend, indices_values, sizeof(indices_values), &indices));
    CHECK(allocate_values(&backend, d_out_values, sizeof(d_out_values), &d_out));
    CHECK(allocate_values(&backend, x_values, sizeof(x_values), &x));
    CHECK(allocate_values(&backend, gamma_values, sizeof(gamma_values), &gamma));
    CHECK(allocate_values(&backend, beta_values, sizeof(beta_values), &beta));
    CHECK(allocate_values(&backend, dy_values, sizeof(dy_values), &dy));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &output));

    CHECK(ml_backend_embedding_lookup_f32(&backend,
                                          &table,
                                          &indices,
                                          &output,
                                          4u,
                                          3u,
                                          3u) == ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, embedding_expected, sizeof(embedding_expected)) == 0);
    CHECK(result[9] == sentinel[9] && result[10] == sentinel[10] &&
          result[11] == sentinel[11]);

    CHECK(ml_backend_embedding_backward_f32(&backend,
                                            &table,
                                            &indices,
                                            &d_out,
                                            4u,
                                            3u,
                                            3u) == ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(d_table_expected), &table));
    CHECK(memcmp(result, d_table_expected, sizeof(d_table_expected)) == 0);

    CHECK(ml_backend_layernorm_f32(&backend,
                                   &x,
                                   &gamma,
                                   &beta,
                                   &output,
                                   2u,
                                   3u,
                                   1.0e-5f) == ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(layernorm_expected), &output));
    for (index = 0u; index < 6u; ++index)
        CHECK(nearly_equal(result[index], layernorm_expected[index]));

    CHECK(ml_backend_layernorm_backward_layout(2u,
                                                3u,
                                                &dgamma_offset,
                                                &dbeta_offset,
                                                &packed_bytes) ==
          ML_BACKEND_STATUS_OK);
    CHECK(dgamma_offset == 6u * sizeof(float));
    CHECK(dbeta_offset == 9u * sizeof(float));
    CHECK(packed_bytes == sizeof(backward_expected));
    CHECK(ml_backend_layernorm_backward_f32(&backend,
                                            &x,
                                            &gamma,
                                            &dy,
                                            &output,
                                            2u,
                                            3u,
                                            1.0e-5f) == ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    for (index = 0u; index < 12u; ++index)
        CHECK(nearly_equal(result[index], backward_expected[index]));

    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &dy) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &beta) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &gamma) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &x) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &d_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &indices) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &table) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_validation_preserves_outputs(void) {
    float table_values[12] = {0.0f};
    const uint8_t good_indices[3] = {0u, 1u, 2u};
    const uint8_t bad_indices[3] = {0u, 4u, 2u};
    const float vector_values[3] = {1.0f, 1.0f, 1.0f};
    const float sentinel[9] = {11.0f, 12.0f, 13.0f,
                               14.0f, 15.0f, 16.0f,
                               17.0f, 18.0f, 19.0f};
    float result[9];
    size_t first = 71u;
    size_t second = 72u;
    size_t third = 73u;
    ml_backend first_backend;
    ml_backend second_backend;
    ml_device_buffer table;
    ml_device_buffer indices;
    ml_device_buffer bad;
    ml_device_buffer vector;
    ml_device_buffer output;
    ml_device_buffer undersized;
    ml_device_buffer malformed;
    ml_device_buffer partial_alias;

    ml_backend_empty(&first_backend);
    ml_backend_empty(&second_backend);
    CHECK(ml_backend_init(&first_backend, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&second_backend, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&first_backend, table_values, sizeof(table_values), &table));
    CHECK(allocate_values(&first_backend, good_indices, sizeof(good_indices), &indices));
    CHECK(allocate_values(&first_backend, bad_indices, sizeof(bad_indices), &bad));
    CHECK(allocate_values(&first_backend, vector_values, sizeof(vector_values), &vector));
    CHECK(allocate_values(&first_backend, sentinel, sizeof(sentinel), &output));
    CHECK(allocate_values(&first_backend, sentinel, sizeof(sentinel) - 1u,
                          &undersized));

    CHECK(ml_backend_embedding_lookup_f32(&first_backend,
                                          &table,
                                          &bad,
                                          &output,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_embedding_lookup_f32(&first_backend,
                                          &table,
                                          &indices,
                                          &table,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial_alias = table;
    partial_alias._handle =
        (unsigned char*)table._handle + sizeof(float);
    partial_alias.size_bytes = sizeof(table_values) - sizeof(float);
    CHECK(ml_backend_embedding_lookup_f32(&first_backend,
                                          &table,
                                          &indices,
                                          &partial_alias,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_embedding_lookup_f32(&second_backend,
                                          &table,
                                          &indices,
                                          &output,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    malformed = output;
    malformed._magic = 0u;
    CHECK(ml_backend_embedding_lookup_f32(&first_backend,
                                          &table,
                                          &indices,
                                          &malformed,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(ml_backend_embedding_lookup_f32(&first_backend,
                                          &table,
                                          &indices,
                                          &undersized,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    table_values[11] = NAN;
    CHECK(ml_backend_copy_to_device(&first_backend,
                                    &table,
                                    0u,
                                    table_values,
                                    sizeof(table_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_embedding_lookup_f32(&first_backend,
                                          &table,
                                          &indices,
                                          &output,
                                          4u,
                                          3u,
                                          3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    table_values[11] = 0.0f;
    CHECK(ml_backend_copy_to_device(&first_backend,
                                    &table,
                                    0u,
                                    table_values,
                                    sizeof(table_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_embedding_backward_f32(&first_backend,
                                            &table,
                                            &indices,
                                            &table,
                                            4u,
                                            3u,
                                            3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial_alias = output;
    partial_alias._handle =
        (unsigned char*)output._handle + sizeof(float);
    partial_alias.size_bytes = sizeof(table_values);
    CHECK(ml_backend_embedding_backward_f32(&first_backend,
                                            &partial_alias,
                                            &indices,
                                            &output,
                                            4u,
                                            3u,
                                            3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_layernorm_f32(&first_backend,
                                   &output,
                                   &vector,
                                   &vector,
                                   &output,
                                   3u,
                                   3u,
                                   1.0e-5f) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial_alias = output;
    partial_alias._handle =
        (unsigned char*)output._handle + sizeof(float);
    partial_alias.size_bytes = sizeof(sentinel);
    CHECK(ml_backend_layernorm_f32(&first_backend,
                                   &output,
                                   &vector,
                                   &vector,
                                   &partial_alias,
                                   3u,
                                   3u,
                                   1.0e-5f) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_layernorm_backward_f32(&first_backend,
                                            &table,
                                            &vector,
                                            &output,
                                            &table,
                                            2u,
                                            3u,
                                            1.0e-5f) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial_alias = table;
    partial_alias._handle =
        (unsigned char*)table._handle + sizeof(float);
    partial_alias.size_bytes = sizeof(table_values);
    CHECK(ml_backend_layernorm_backward_f32(&first_backend,
                                            &table,
                                            &vector,
                                            &output,
                                            &partial_alias,
                                            2u,
                                            3u,
                                            1.0e-5f) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_layernorm_backward_f32(&first_backend,
                                            &table,
                                            &vector,
                                            &output,
                                            &undersized,
                                            2u,
                                            3u,
                                            1.0e-5f) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_layernorm_f32(&first_backend,
                                   &output,
                                   &vector,
                                   &vector,
                                   &undersized,
                                   3u,
                                   3u,
                                   1.0e-5f) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_layernorm_f32(&first_backend,
                                   &output,
                                   &vector,
                                   &vector,
                                   &table,
                                   0u,
                                   3u,
                                   1.0e-5f) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_layernorm_f32(&first_backend,
                                   &output,
                                   &vector,
                                   &vector,
                                   &table,
                                   3u,
                                   3u,
                                   NAN) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_layernorm_backward_layout(0u,
                                                3u,
                                                &first,
                                                &second,
                                                &third) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(first == 71u && second == 72u && third == 73u);
    CHECK(ml_backend_layernorm_backward_layout(2u,
                                                3u,
                                                &first,
                                                &first,
                                                &third) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(first == 71u && second == 72u && third == 73u);
    CHECK(ml_backend_layernorm_backward_layout((size_t)INT32_MAX + 1u,
                                                3u,
                                                &first,
                                                &second,
                                                &third) ==
          ML_BACKEND_STATUS_OVERFLOW);
    CHECK(first == 71u && second == 72u && third == 73u);
    CHECK(read_values(&first_backend, result, sizeof(result), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);

    CHECK(ml_device_buffer_free(&first_backend, &undersized) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&first_backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&first_backend, &vector) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&first_backend, &bad) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&first_backend, &indices) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&first_backend, &table) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&second_backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&first_backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_mock_faults_and_reuse(void) {
    const float table_values[6] = {1.0f, 2.0f, 3.0f,
                                   4.0f, 5.0f, 6.0f};
    const uint8_t indices_values[1] = {1u};
    const float sentinel[3] = {-1.0f, -2.0f, -3.0f};
    const float expected[3] = {4.0f, 5.0f, 6.0f};
    float result[3];
    ml_backend backend;
    ml_device_buffer table;
    ml_device_buffer indices;
    ml_device_buffer output;

    ml_backend_empty(&backend);
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_MOCK, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, table_values, sizeof(table_values), &table));
    CHECK(allocate_values(&backend, indices_values, sizeof(indices_values), &indices));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &output));

    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_ALLOCATION,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_embedding_lookup_f32(&backend,
                                          &table,
                                          &indices,
                                          &output,
                                          2u,
                                          3u,
                                          1u) ==
          ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_EMBEDDING_LOOKUP,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_embedding_lookup_f32(&backend,
                                          &table,
                                          &indices,
                                          &output,
                                          2u,
                                          3u,
                                          1u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_mock_reset_faults(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_embedding_lookup_f32(&backend,
                                          &table,
                                          &indices,
                                          &output,
                                          2u,
                                          3u,
                                          1u) == ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, expected, sizeof(expected)) == 0);

    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &indices) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &table) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_attention_known_answers(ml_backend_kind kind) {
    const float q_single[4] = {1.0f, 2.0f, 0.0f, 0.0f};
    const float k_single[4] = {1.0f, 1.0f, 0.0f, 0.0f};
    const float v_single[4] = {10.0f, 20.0f, 0.0f, 0.0f};
    const float d_out_single[4] = {1.0f, 1.0f, 0.0f, 0.0f};
    const float masked_d_out[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float forward_expected[2] = {10.0f, 15.0f};
    const float backward_expected[6] = {
        0.0f, 0.0f, -5.0f, 5.0f, 1.5f, 0.5f
    };
    const float masked_backward_expected[6] = {
        0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f
    };
    const float q_multi[4] = {1.0f, 2.0f, 1.0f, 1.0f};
    const float k_multi[4] = {1.0f, 1.0f, 1.0f, 2.0f};
    const float v_multi[4] = {10.0f, 20.0f, 3.0f, 7.0f};
    const float multi_expected[4] = {10.0f, 15.0f, 3.0f, 5.9242344f};
    const float sentinel[14] = {
        -1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f, -7.0f,
        -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f
    };
    float result[14];
    size_t dk_offset = 101u;
    size_t dv_offset = 102u;
    size_t total_size = 103u;
    size_t index;
    ml_backend backend;
    ml_device_buffer q;
    ml_device_buffer k;
    ml_device_buffer v;
    ml_device_buffer d_out;
    ml_device_buffer output;
    ml_device_buffer packed;

    ml_backend_empty(&backend);
    CHECK(ml_backend_init(&backend, kind, 0) == ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, q_single, sizeof(q_single), &q));
    CHECK(allocate_values(&backend, k_single, sizeof(k_single), &k));
    CHECK(allocate_values(&backend, v_single, sizeof(v_single), &v));
    CHECK(allocate_values(&backend, d_out_single, sizeof(d_out_single), &d_out));
    CHECK(allocate_values(&backend, sentinel, 6u * sizeof(float), &output));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &packed));

    CHECK(ml_backend_causal_attention_f32(&backend,
                                           &q,
                                           &k,
                                           &v,
                                           &output,
                                           1u,
                                           2u,
                                           1u,
                                           1u) == ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, 6u * sizeof(float), &output));
    for (index = 0u; index < 2u; ++index)
        CHECK(nearly_equal(result[index], forward_expected[index]));
    for (index = 2u; index < 6u; ++index)
        CHECK(result[index] == sentinel[index]);

    CHECK(ml_backend_causal_attention_backward_layout(1u,
                                                       2u,
                                                       1u,
                                                       1u,
                                                       &dk_offset,
                                                       &dv_offset,
                                                       &total_size) ==
          ML_BACKEND_STATUS_OK);
    CHECK(dk_offset == 2u * sizeof(float));
    CHECK(dv_offset == 4u * sizeof(float));
    CHECK(total_size == 6u * sizeof(float));
    CHECK(ml_backend_causal_attention_backward_f32(&backend,
                                                    &q,
                                                    &k,
                                                    &v,
                                                    &d_out,
                                                    &packed,
                                                    1u,
                                                    2u,
                                                    1u,
                                                    1u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &packed));
    for (index = 0u; index < 6u; ++index)
        CHECK(nearly_equal(result[index], backward_expected[index]));
    for (index = 6u; index < 14u; ++index)
        CHECK(result[index] == sentinel[index]);

    CHECK(ml_backend_copy_to_device(&backend, &d_out, 0u, masked_d_out,
                                    sizeof(masked_d_out)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(&backend,
                                                    &q,
                                                    &k,
                                                    &v,
                                                    &d_out,
                                                    &packed,
                                                    1u,
                                                    2u,
                                                    1u,
                                                    1u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &packed));
    for (index = 0u; index < 6u; ++index)
        CHECK(result[index] == masked_backward_expected[index]);
    for (index = 6u; index < 14u; ++index)
        CHECK(result[index] == sentinel[index]);

    CHECK(ml_backend_copy_to_device(&backend, &q, 0u, q_multi,
                                    sizeof(q_multi)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&backend, &k, 0u, k_multi,
                                    sizeof(k_multi)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&backend, &v, 0u, v_multi,
                                    sizeof(v_multi)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&backend, &output, 0u, sentinel,
                                    6u * sizeof(float)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&backend,
                                           &q,
                                           &k,
                                           &v,
                                           &output,
                                           1u,
                                           2u,
                                           2u,
                                           2u) == ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, 6u * sizeof(float), &output));
    for (index = 0u; index < 4u; ++index)
        CHECK(nearly_equal(result[index], multi_expected[index]));
    CHECK(result[4] == sentinel[4] && result[5] == sentinel[5]);

    CHECK(ml_backend_causal_attention_f32(&backend,
                                           &q,
                                           &k,
                                           &v,
                                           &output,
                                           1u,
                                           1u,
                                           2u,
                                           2u) == ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, 2u * sizeof(float), &output));
    CHECK(result[0] == v_multi[0] && result[1] == v_multi[1]);
    CHECK(ml_backend_causal_attention_backward_f32(&backend,
                                                    &q,
                                                    &k,
                                                    &v,
                                                    &d_out,
                                                    &packed,
                                                    1u,
                                                    1u,
                                                    2u,
                                                    2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &packed));
    for (index = 0u; index < 6u; ++index)
        CHECK(result[index] == masked_backward_expected[index]);
    for (index = 6u; index < 14u; ++index)
        CHECK(result[index] == sentinel[index]);

    CHECK(ml_device_buffer_free(&backend, &packed) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &d_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &v) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &k) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &q) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_attention_validation_and_faults(void) {
    float q_values[4] = {1.0f, 2.0f, 1.0f, 1.0f};
    float k_values[4] = {1.0f, 1.0f, 1.0f, 2.0f};
    float v_values[4] = {10.0f, 20.0f, 3.0f, 7.0f};
    float d_out_values[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float sentinel[14] = {
        -21.0f, -22.0f, -23.0f, -24.0f, -25.0f, -26.0f, -27.0f,
        -28.0f, -29.0f, -30.0f, -31.0f, -32.0f, -33.0f, -34.0f
    };
    float result[14];
    size_t first = 41u;
    size_t second = 42u;
    size_t third = 43u;
    ml_backend backend;
    ml_backend other_backend;
    ml_device_buffer q;
    ml_device_buffer k;
    ml_device_buffer v;
    ml_device_buffer d_out;
    ml_device_buffer output;
    ml_device_buffer packed;
    ml_device_buffer undersized;
    ml_device_buffer partial;
    ml_device_buffer alias;

    ml_backend_empty(&backend);
    ml_backend_empty(&other_backend);
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_MOCK, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&other_backend, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, q_values, sizeof(q_values), &q));
    CHECK(allocate_values(&backend, k_values, sizeof(k_values), &k));
    CHECK(allocate_values(&backend, v_values, sizeof(v_values), &v));
    CHECK(allocate_values(&backend, d_out_values, sizeof(d_out_values), &d_out));
    CHECK(allocate_values(&backend, sentinel, 6u * sizeof(float), &output));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &packed));
    CHECK(allocate_values(&backend, sentinel, sizeof(float), &undersized));

    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &output,
                                           1u, 2u, 3u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &output,
                                           SIZE_MAX, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_OVERFLOW);
    CHECK(ml_backend_causal_attention_f32(&other_backend,
                                           &q, &k, &v, &output,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &undersized,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &q,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial = q;
    partial._handle = (unsigned char*)q._handle + sizeof(float);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &partial,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    alias = q;
    alias.size_bytes = 12u * sizeof(float);
    CHECK(ml_backend_causal_attention_backward_f32(
              &backend, &q, &k, &v, &d_out, &alias,
              1u, 2u, 2u, 2u) == ML_BACKEND_STATUS_INVALID_ARGUMENT);
    alias._handle = (unsigned char*)q._handle + sizeof(float);
    CHECK(ml_backend_causal_attention_backward_f32(
              &backend, &q, &k, &v, &d_out, &alias,
              1u, 2u, 2u, 2u) == ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_causal_attention_backward_f32(
              &backend, &q, &k, &v, &d_out, &undersized,
              1u, 2u, 2u, 2u) == ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_causal_attention_backward_layout(1u, 2u, 2u, 2u,
                                                       &first, &first, &third) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(first == 41u && second == 42u && third == 43u);

    q_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&backend, &q, 0u, q_values,
                                    sizeof(q_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &output,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    q_values[0] = 1.0f;
    CHECK(ml_backend_copy_to_device(&backend, &q, 0u, q_values,
                                    sizeof(q_values)) == ML_BACKEND_STATUS_OK);
    k_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&backend, &k, 0u, k_values,
                                    sizeof(k_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &output,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    k_values[0] = 1.0f;
    CHECK(ml_backend_copy_to_device(&backend, &k, 0u, k_values,
                                    sizeof(k_values)) == ML_BACKEND_STATUS_OK);
    v_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&backend, &v, 0u, v_values,
                                    sizeof(v_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &output,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    v_values[0] = 10.0f;
    CHECK(ml_backend_copy_to_device(&backend, &v, 0u, v_values,
                                    sizeof(v_values)) == ML_BACKEND_STATUS_OK);
    q_values[0] = FLT_MAX;
    q_values[1] = 2.0f;
    CHECK(ml_backend_copy_to_device(&backend, &q, 0u, q_values,
                                    sizeof(q_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &q, &v, &output,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    q_values[0] = 1.0f;
    CHECK(ml_backend_copy_to_device(&backend, &q, 0u, q_values,
                                    sizeof(q_values)) == ML_BACKEND_STATUS_OK);
    d_out_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&backend, &d_out, 0u, d_out_values,
                                    sizeof(d_out_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(
              &backend, &q, &k, &v, &d_out, &packed,
              1u, 2u, 2u, 2u) == ML_BACKEND_STATUS_INVALID_STATE);
    d_out_values[0] = 1.0f;
    CHECK(ml_backend_copy_to_device(&backend, &d_out, 0u, d_out_values,
                                    sizeof(d_out_values)) ==
          ML_BACKEND_STATUS_OK);

    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_ALLOCATION,
                                    3u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(
              &backend, &q, &k, &v, &d_out, &packed,
              1u, 2u, 2u, 2u) == ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_ATTENTION_FORWARD,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &output,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_ATTENTION_BACKWARD,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(
              &backend, &q, &k, &v, &d_out, &packed,
              1u, 2u, 2u, 2u) == ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(read_values(&backend, result, 6u * sizeof(float), &output));
    CHECK(memcmp(result, sentinel, 6u * sizeof(float)) == 0);
    CHECK(read_values(&backend, result, sizeof(result), &packed));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_mock_reset_faults(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_f32(&backend, &q, &k, &v, &output,
                                           1u, 2u, 2u, 2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_causal_attention_backward_f32(
              &backend, &q, &k, &v, &d_out, &packed,
              1u, 2u, 2u, 2u) == ML_BACKEND_STATUS_OK);

    CHECK(ml_device_buffer_free(&backend, &undersized) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &packed) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &d_out) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &v) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &k) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &q) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&other_backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_residual_known_answers(ml_backend_kind kind) {
    const float left_values[6] = {1.0f, -2.0f, 3.0f, 4.0f, 5.0f, -6.0f};
    const float right_values[6] = {0.5f, 2.0f, -3.0f, -1.0f, 0.25f, 6.0f};
    const float expected[6] = {1.5f, 0.0f, 0.0f, 3.0f, 5.25f, 0.0f};
    const float doubled[6] = {2.0f, -4.0f, 6.0f, 8.0f, 10.0f, -12.0f};
    const float sentinel[8] = {
        -31.0f, -32.0f, -33.0f, -34.0f,
        -35.0f, -36.0f, -37.0f, -38.0f
    };
    float result[8];
    ml_backend backend;
    ml_device_buffer left;
    ml_device_buffer right;
    ml_device_buffer output;

    ml_backend_empty(&backend);
    CHECK(ml_backend_init(&backend, kind, 0) == ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, left_values, sizeof(left_values), &left));
    CHECK(allocate_values(&backend, right_values, sizeof(right_values), &right));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &output));
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, expected, sizeof(expected)) == 0);
    CHECK(result[6] == sentinel[6] && result[7] == sentinel[7]);

    CHECK(ml_backend_copy_to_device(&backend, &output, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &left, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, doubled, sizeof(doubled)) == 0);
    CHECK(result[6] == sentinel[6] && result[7] == sentinel[7]);

    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &right) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &left) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_residual_validation_and_faults(void) {
    float left_values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float right_values[4] = {5.0f, 6.0f, 7.0f, 8.0f};
    const float sentinel[6] = {
        -41.0f, -42.0f, -43.0f, -44.0f, -45.0f, -46.0f
    };
    const float expected[4] = {6.0f, 8.0f, 10.0f, 12.0f};
    float result[6];
    ml_backend backend;
    ml_backend other_backend;
    ml_device_buffer left;
    ml_device_buffer right;
    ml_device_buffer output;
    ml_device_buffer undersized;
    ml_device_buffer partial_alias;

    ml_backend_empty(&backend);
    ml_backend_empty(&other_backend);
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_MOCK, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&other_backend, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, left_values, sizeof(left_values), &left));
    CHECK(allocate_values(&backend, right_values, sizeof(right_values), &right));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &output));
    CHECK(allocate_values(&backend, sentinel, sizeof(float), &undersized));

    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &output, 0u, 4u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &output,
              (size_t)INT32_MAX + 1u, 1u) == ML_BACKEND_STATUS_OVERFLOW);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &undersized, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_residual_add_f32(
              &other_backend, &left, &right, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &left, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial_alias = left;
    partial_alias._handle =
        (unsigned char*)left._handle + sizeof(float);
    partial_alias.size_bytes = sizeof(left_values);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &partial_alias, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);

    left_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&backend, &left, 0u, left_values,
                                    sizeof(left_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    left_values[0] = FLT_MAX;
    CHECK(ml_backend_copy_to_device(&backend, &left, 0u, left_values,
                                    sizeof(left_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &left, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    left_values[0] = 1.0f;
    CHECK(ml_backend_copy_to_device(&backend, &left, 0u, left_values,
                                    sizeof(left_values)) == ML_BACKEND_STATUS_OK);

    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_ALLOCATION,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_RESIDUAL_ADD,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_mock_reset_faults(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_residual_add_f32(
              &backend, &left, &right, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, expected, sizeof(expected)) == 0);
    CHECK(result[4] == sentinel[4] && result[5] == sentinel[5]);

    CHECK(ml_device_buffer_free(&backend, &undersized) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &right) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &left) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&other_backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_relu_known_answers(ml_backend_kind kind) {
    const float input_values[6] = {-2.0f, -0.0f, 0.0f, 3.0f, -4.0f, 5.0f};
    const float upstream_values[6] = {7.0f, 8.0f, 9.0f, -2.0f, 3.0f, 0.5f};
    const float expected_forward[6] = {0.0f, 0.0f, 0.0f, 3.0f, 0.0f, 5.0f};
    const float expected_backward[6] = {0.0f, 0.0f, 0.0f, -2.0f, 0.0f, 0.5f};
    const float sentinel[8] = {
        -51.0f, -52.0f, -53.0f, -54.0f,
        -55.0f, -56.0f, -57.0f, -58.0f
    };
    float result[8];
    ml_backend backend;
    ml_device_buffer input;
    ml_device_buffer upstream;
    ml_device_buffer output;

    ml_backend_empty(&backend);
    CHECK(ml_backend_init(&backend, kind, 0) == ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, input_values, sizeof(input_values), &input));
    CHECK(allocate_values(&backend, upstream_values,
                          sizeof(upstream_values), &upstream));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &output));
    CHECK(ml_backend_relu_f32(&backend, &input, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, expected_forward, sizeof(expected_forward)) == 0);
    CHECK(result[6] == sentinel[6] && result[7] == sentinel[7]);

    CHECK(ml_backend_copy_to_device(&backend, &output, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_backward_f32(
              &backend, &input, &upstream, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, expected_backward, sizeof(expected_backward)) == 0);
    CHECK(result[6] == sentinel[6] && result[7] == sentinel[7]);

    CHECK(ml_backend_copy_to_device(&backend, &output, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_backward_f32(
              &backend, &input, &input, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(result[0] == 0.0f && result[1] == 0.0f && result[2] == 0.0f &&
          result[3] == 3.0f && result[4] == 0.0f && result[5] == 5.0f);

    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &upstream) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &input) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_relu_validation_and_faults(void) {
    float input_values[4] = {-1.0f, 0.0f, 2.0f, 3.0f};
    float upstream_values[4] = {4.0f, 5.0f, 6.0f, 7.0f};
    const float sentinel[6] = {
        -61.0f, -62.0f, -63.0f, -64.0f, -65.0f, -66.0f
    };
    const float expected_forward[4] = {0.0f, 0.0f, 2.0f, 3.0f};
    float result[6];
    ml_backend backend;
    ml_backend other_backend;
    ml_device_buffer input;
    ml_device_buffer upstream;
    ml_device_buffer output;
    ml_device_buffer undersized;
    ml_device_buffer partial_alias;

    ml_backend_empty(&backend);
    ml_backend_empty(&other_backend);
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_MOCK, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&other_backend, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, input_values, sizeof(input_values), &input));
    CHECK(allocate_values(&backend, upstream_values,
                          sizeof(upstream_values), &upstream));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &output));
    CHECK(allocate_values(&backend, sentinel, sizeof(float), &undersized));

    CHECK(ml_backend_relu_f32(&backend, &input, &output, 0u, 4u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_relu_f32(&backend, &input, &output,
                              (size_t)INT32_MAX + 1u, 1u) ==
          ML_BACKEND_STATUS_OVERFLOW);
    CHECK(ml_backend_relu_f32(&backend, &input, &undersized, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_relu_f32(&other_backend, &input, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(ml_backend_relu_f32(&backend, &input, &input, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial_alias = input;
    partial_alias._handle = (unsigned char*)input._handle + sizeof(float);
    partial_alias.size_bytes = sizeof(input_values);
    CHECK(ml_backend_relu_f32(&backend, &input, &partial_alias, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_relu_backward_f32(
              &backend, &input, &upstream, &upstream, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial_alias = upstream;
    partial_alias._handle =
        (unsigned char*)upstream._handle + sizeof(float);
    partial_alias.size_bytes = sizeof(upstream_values);
    CHECK(ml_backend_relu_backward_f32(
              &backend, &input, &upstream, &partial_alias, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);

    input_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&backend, &input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_f32(&backend, &input, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(ml_backend_relu_backward_f32(
              &backend, &input, &upstream, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    input_values[0] = -1.0f;
    CHECK(ml_backend_copy_to_device(&backend, &input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    upstream_values[0] = INFINITY;
    CHECK(ml_backend_copy_to_device(&backend, &upstream, 0u, upstream_values,
                                    sizeof(upstream_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_backward_f32(
              &backend, &input, &upstream, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    upstream_values[0] = 4.0f;
    CHECK(ml_backend_copy_to_device(&backend, &upstream, 0u, upstream_values,
                                    sizeof(upstream_values)) == ML_BACKEND_STATUS_OK);

    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_ALLOCATION,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_f32(&backend, &input, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_RELU_FORWARD,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_f32(&backend, &input, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_RELU_BACKWARD,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_backward_f32(
              &backend, &input, &upstream, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_mock_reset_faults(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_relu_f32(&backend, &input, &output, 2u, 2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, expected_forward, sizeof(expected_forward)) == 0);
    CHECK(result[4] == sentinel[4] && result[5] == sentinel[5]);

    CHECK(ml_device_buffer_free(&backend, &undersized) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &upstream) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &input) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&other_backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_bias_add_contracts(ml_backend_kind kind) {
    float input_values[6] = {1.0f, -2.0f, 3.0f, 4.0f, 5.0f, -6.0f};
    float bias_values[3] = {0.5f, 2.0f, -3.0f};
    const float expected[6] = {1.5f, 0.0f, 0.0f, 4.5f, 7.0f, -9.0f};
    const float sentinel[8] = {
        -71.0f, -72.0f, -73.0f, -74.0f,
        -75.0f, -76.0f, -77.0f, -78.0f
    };
    float result[8];
    ml_backend backend;
    ml_device_buffer input;
    ml_device_buffer bias;
    ml_device_buffer output;
    ml_device_buffer partial_alias;

    ml_backend_empty(&backend);
    CHECK(ml_backend_init(&backend, kind, 0) == ML_BACKEND_STATUS_OK);
    CHECK(allocate_values(&backend, input_values, sizeof(input_values), &input));
    CHECK(allocate_values(&backend, bias_values, sizeof(bias_values), &bias));
    CHECK(allocate_values(&backend, sentinel, sizeof(sentinel), &output));
    CHECK(ml_backend_bias_add_f32(
              &backend, &input, &bias, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, expected, sizeof(expected)) == 0);
    CHECK(result[6] == sentinel[6] && result[7] == sentinel[7]);

    CHECK(ml_backend_copy_to_device(&backend, &output, 0u, sentinel,
                                    sizeof(sentinel)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_bias_add_f32(
              &backend, &input, &bias, &input, 2u, 3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    partial_alias = input;
    partial_alias._handle = (unsigned char*)input._handle + sizeof(float);
    partial_alias.size_bytes = sizeof(input_values);
    CHECK(ml_backend_bias_add_f32(
              &backend, &input, &bias, &partial_alias, 2u, 3u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    input_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&backend, &input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_bias_add_f32(
              &backend, &input, &bias, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    input_values[0] = FLT_MAX;
    bias_values[0] = FLT_MAX;
    CHECK(ml_backend_copy_to_device(&backend, &input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&backend, &bias, 0u, bias_values,
                                    sizeof(bias_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_bias_add_f32(
              &backend, &input, &bias, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    input_values[0] = 1.0f;
    bias_values[0] = 0.5f;
    CHECK(ml_backend_copy_to_device(&backend, &input, 0u, input_values,
                                    sizeof(input_values)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&backend, &bias, 0u, bias_values,
                                    sizeof(bias_values)) == ML_BACKEND_STATUS_OK);
    if (kind == ML_BACKEND_KIND_MOCK) {
        CHECK(ml_backend_mock_set_fault(&backend,
                                        ML_BACKEND_MOCK_FAIL_ALLOCATION,
                                        1u) == ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_bias_add_f32(
                  &backend, &input, &bias, &output, 2u, 3u) ==
              ML_BACKEND_STATUS_OUT_OF_MEMORY);
        CHECK(ml_backend_mock_set_fault(&backend,
                                        ML_BACKEND_MOCK_FAIL_BIAS_ADD,
                                        1u) == ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_bias_add_f32(
                  &backend, &input, &bias, &output, 2u, 3u) ==
              ML_BACKEND_STATUS_DEVICE_ERROR);
        CHECK(ml_backend_mock_reset_faults(&backend) == ML_BACKEND_STATUS_OK);
    }
    CHECK(read_values(&backend, result, sizeof(result), &output));
    CHECK(memcmp(result, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_bias_add_f32(
              &backend, &input, &bias, &output, 2u, 3u) ==
          ML_BACKEND_STATUS_OK);

    CHECK(ml_device_buffer_free(&backend, &output) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &bias) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&backend, &input) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

int main(void) {
    if (!test_known_answers(ML_BACKEND_KIND_CPU) ||
        !test_known_answers(ML_BACKEND_KIND_MOCK) ||
        !test_validation_preserves_outputs() ||
        !test_mock_faults_and_reuse() ||
        !test_attention_known_answers(ML_BACKEND_KIND_CPU) ||
        !test_attention_known_answers(ML_BACKEND_KIND_MOCK) ||
        !test_attention_validation_and_faults() ||
        !test_residual_known_answers(ML_BACKEND_KIND_CPU) ||
        !test_residual_known_answers(ML_BACKEND_KIND_MOCK) ||
        !test_residual_validation_and_faults() ||
        !test_relu_known_answers(ML_BACKEND_KIND_CPU) ||
        !test_relu_known_answers(ML_BACKEND_KIND_MOCK) ||
        !test_relu_validation_and_faults() ||
        !test_bias_add_contracts(ML_BACKEND_KIND_CPU) ||
        !test_bias_add_contracts(ML_BACKEND_KIND_MOCK)) return 1;
    (void)puts("SC1 FP32 MODEL OPERATIONS CPU RESULT: PASS");
    return 0;
}
