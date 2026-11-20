#include "ml_backend.h"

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
    CHECK(ml_backend_layernorm_f32(&first_backend,
                                   &output,
                                   &vector,
                                   &vector,
                                   &output,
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

int main(void) {
    if (!test_known_answers(ML_BACKEND_KIND_CPU) ||
        !test_known_answers(ML_BACKEND_KIND_MOCK) ||
        !test_validation_preserves_outputs() ||
        !test_mock_faults_and_reuse()) return 1;
    (void)puts("SC1 FP32 EMBEDDING/LAYERNORM CPU RESULT: PASS");
    return 0;
}
