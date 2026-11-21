#include "ml_backend.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(condition)                                                      \
    do {                                                                      \
        if (!(condition)) {                                                   \
            (void)fprintf(stderr,                                             \
                          "backend test failed at %s:%d: %s\n",              \
                          __FILE__,                                           \
                          __LINE__,                                           \
                          #condition);                                        \
            return 0;                                                         \
        }                                                                     \
    } while (0)

static int test_status_and_size_contracts(void) {
    size_t result = 77u;
    CHECK(strcmp(ml_backend_status_to_string(ML_BACKEND_STATUS_OK),
                 "TEPEGOZ_BACKEND_OK") == 0);
    CHECK(strcmp(ml_backend_status_to_string((ml_backend_status)999),
                 "TEPEGOZ_BACKEND_UNKNOWN") == 0);
    CHECK(ml_backend_status_to_ml_status(ML_BACKEND_STATUS_OK) ==
          ML_STATUS_OK);
    CHECK(ml_backend_status_to_ml_status(ML_BACKEND_STATUS_INVALID_DEVICE) ==
          ML_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_status_to_ml_status(ML_BACKEND_STATUS_UNAVAILABLE) ==
          ML_STATUS_INVALID_STATE);

    CHECK(ml_backend_buffer_size(3u, sizeof(float), &result) ==
          ML_BACKEND_STATUS_OK);
    CHECK(result == 3u * sizeof(float));
    CHECK(ml_backend_buffer_size(0u, sizeof(float), &result) ==
          ML_BACKEND_STATUS_OK);
    CHECK(result == 0u);
    result = 77u;
    CHECK(ml_backend_buffer_size(SIZE_MAX, 2u, &result) ==
          ML_BACKEND_STATUS_OVERFLOW);
    CHECK(result == 77u);
    CHECK(ml_backend_buffer_size(1u, 0u, &result) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(result == 77u);
    return 1;
}

static int test_enumeration_and_explicit_selection(void) {
    ml_backend backend;
    ml_backend_device_info info;
    ml_backend_device_info sentinel;
    size_t count = 99u;
    int supported = -1;

    ml_backend_empty(&backend);
    CHECK(ml_backend_is_empty(&backend));
    backend._kind = (int)ML_BACKEND_KIND_CUDA;
    CHECK(!ml_backend_is_empty(&backend));
    ml_backend_empty(&backend);

    CHECK(ml_backend_device_count(ML_BACKEND_KIND_CPU, &count) ==
          ML_BACKEND_STATUS_OK);
    CHECK(count == 1u);
    CHECK(ml_backend_device_info_at(ML_BACKEND_KIND_CPU, 0, &info) ==
          ML_BACKEND_STATUS_OK);
    CHECK(info.kind == ML_BACKEND_KIND_CPU);
    CHECK(info.device_index == 0);
    CHECK(info.precision_flags == ML_BACKEND_PRECISION_FP32);
    CHECK(info.name[0] != '\0');

    memset(&sentinel, 0x5a, sizeof(sentinel));
    info = sentinel;
    CHECK(ml_backend_device_info_at(ML_BACKEND_KIND_CPU, 1, &info) ==
          ML_BACKEND_STATUS_INVALID_DEVICE);
    CHECK(memcmp(&info, &sentinel, sizeof(info)) == 0);

    count = 99u;
#ifdef TEPEGOZ_HAS_CUDA
    CHECK(ml_backend_device_count(ML_BACKEND_KIND_CUDA, &count) ==
          ML_BACKEND_STATUS_OK);
    CHECK(count > 0u && count <= (size_t)INT_MAX);
    CHECK(ml_backend_device_info_at(ML_BACKEND_KIND_CUDA, 0, &info) ==
          ML_BACKEND_STATUS_OK);
    CHECK(info.kind == ML_BACKEND_KIND_CUDA);
    CHECK(info.device_index == 0);
    CHECK(info.name[0] != '\0');
    info = sentinel;
    CHECK(ml_backend_device_info_at(ML_BACKEND_KIND_CUDA,
                                    (int)count,
                                    &info) ==
          ML_BACKEND_STATUS_INVALID_DEVICE);
    CHECK(memcmp(&info, &sentinel, sizeof(info)) == 0);
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_is_valid(&backend));
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
#else
    CHECK(ml_backend_device_count(ML_BACKEND_KIND_CUDA, &count) ==
          ML_BACKEND_STATUS_UNAVAILABLE);
    CHECK(count == 99u);
    info = sentinel;
    CHECK(ml_backend_device_info_at(ML_BACKEND_KIND_CUDA, 0, &info) ==
          ML_BACKEND_STATUS_UNAVAILABLE);
    CHECK(memcmp(&info, &sentinel, sizeof(info)) == 0);

    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_UNAVAILABLE);
    CHECK(ml_backend_is_empty(&backend));
#endif
    CHECK(ml_backend_init(&backend, (ml_backend_kind)999, 0) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_is_empty(&backend));
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_CPU, -1) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(ml_backend_is_empty(&backend));
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_CPU, 1) ==
          ML_BACKEND_STATUS_INVALID_DEVICE);
    CHECK(ml_backend_is_empty(&backend));
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_is_valid(&backend));
    CHECK(ml_backend_identity(&backend, &info) == ML_BACKEND_STATUS_OK);
    CHECK(info.kind == ML_BACKEND_KIND_CPU);
    CHECK(ml_backend_supports_precision(&backend,
                                        ML_BACKEND_PRECISION_FP32,
                                        &supported) == ML_BACKEND_STATUS_OK);
    CHECK(supported == 1);
    CHECK(ml_backend_supports_precision(&backend,
                                        ML_BACKEND_PRECISION_FP16,
                                        &supported) == ML_BACKEND_STATUS_OK);
    CHECK(supported == 0);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_cpu_buffer_ownership_and_roundtrip(void) {
    ml_backend first;
    ml_backend second;
    ml_device_buffer buffer;
    const uint32_t input[4] = {
        UINT32_C(0x01020304),
        UINT32_C(0x11223344),
        UINT32_C(0xaabbccdd),
        UINT32_C(0xf0e1d2c3)
    };
    uint32_t output[4] = {0u, 0u, 0u, 0u};
    uint32_t preserved[4] = {7u, 7u, 7u, 7u};

    ml_backend_empty(&first);
    ml_backend_empty(&second);
    ml_device_buffer_empty(&buffer);
    CHECK(ml_backend_init(&first, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&second, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    first._live_allocations = SIZE_MAX;
    CHECK(ml_device_buffer_alloc(&first, sizeof(input), &buffer) ==
          ML_BACKEND_STATUS_OVERFLOW);
    CHECK(ml_device_buffer_is_empty(&buffer));
    first._live_allocations = 0u;
    CHECK(ml_device_buffer_alloc(&first, sizeof(input), &buffer) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_is_valid(&buffer));
    CHECK(ml_backend_copy_to_device(&first,
                                    &buffer,
                                    0u,
                                    input,
                                    sizeof(input)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_synchronize(&first) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_host(&first,
                                  output,
                                  &buffer,
                                  0u,
                                  sizeof(output)) == ML_BACKEND_STATUS_OK);
    CHECK(memcmp(input, output, sizeof(input)) == 0);
    CHECK(ml_backend_copy_to_device(&first,
                                    &buffer,
                                    sizeof(input),
                                    NULL,
                                    0u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&first,
                                    &buffer,
                                    0u,
                                    NULL,
                                    1u) ==
          ML_BACKEND_STATUS_INVALID_ARGUMENT);

    CHECK(ml_backend_copy_to_host(&first,
                                  preserved,
                                  &buffer,
                                  sizeof(input) - 1u,
                                  2u) == ML_BACKEND_STATUS_INVALID_ARGUMENT);
    CHECK(preserved[0] == 7u && preserved[1] == 7u &&
          preserved[2] == 7u && preserved[3] == 7u);
    CHECK(ml_device_buffer_free(&second, &buffer) ==
          ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(ml_device_buffer_is_valid(&buffer));
    CHECK(ml_backend_free(&first) == ML_BACKEND_STATUS_INVALID_STATE);
    CHECK(ml_backend_is_valid(&first));
    CHECK(ml_device_buffer_free(&first, &buffer) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_is_empty(&buffer));
    CHECK(ml_device_buffer_free(&first, &buffer) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&first) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&second) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_mock_failures_preserve_state(void) {
    ml_backend backend;
    ml_device_buffer buffer;
    const unsigned char initial[4] = {1u, 2u, 3u, 4u};
    const unsigned char replacement[4] = {9u, 8u, 7u, 6u};
    unsigned char output[4] = {0u, 0u, 0u, 0u};
    unsigned char preserved[4] = {5u, 5u, 5u, 5u};

    ml_backend_empty(&backend);
    ml_device_buffer_empty(&buffer);
    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_MOCK, 0) ==
          ML_BACKEND_STATUS_OK);

    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_ALLOCATION,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_alloc(&backend, sizeof(initial), &buffer) ==
          ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_device_buffer_is_empty(&buffer));
    CHECK(ml_backend_mock_reset_faults(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_alloc(&backend, sizeof(initial), &buffer) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&backend,
                                    &buffer,
                                    0u,
                                    initial,
                                    sizeof(initial)) == ML_BACKEND_STATUS_OK);

    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_HOST_TO_DEVICE,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&backend,
                                    &buffer,
                                    0u,
                                    replacement,
                                    sizeof(replacement)) ==
          ML_BACKEND_STATUS_COPY_FAILED);
    CHECK(ml_backend_mock_reset_faults(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_host(&backend,
                                  output,
                                  &buffer,
                                  0u,
                                  sizeof(output)) == ML_BACKEND_STATUS_OK);
    CHECK(memcmp(output, initial, sizeof(initial)) == 0);

    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_DEVICE_TO_HOST,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_host(&backend,
                                  preserved,
                                  &buffer,
                                  0u,
                                  sizeof(preserved)) ==
          ML_BACKEND_STATUS_COPY_FAILED);
    CHECK(preserved[0] == 5u && preserved[1] == 5u &&
          preserved[2] == 5u && preserved[3] == 5u);

    CHECK(ml_backend_mock_set_fault(&backend,
                                    ML_BACKEND_MOCK_FAIL_SYNCHRONIZE,
                                    1u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_synchronize(&backend) ==
          ML_BACKEND_STATUS_SYNCHRONIZATION_FAILED);
    CHECK(ml_backend_mock_reset_faults(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_synchronize(&backend) == ML_BACKEND_STATUS_OK);

    CHECK(ml_device_buffer_free(&backend, &buffer) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_cpu_and_mock_gemm_contracts(void) {
    float a_values[6] = {1.0f, 2.0f, 3.0f,
                         4.0f, 5.0f, 6.0f};
    float b_values[6] = {7.0f, 8.0f,
                         9.0f, 10.0f,
                         11.0f, 12.0f};
    const float expected[4] = {58.0f, 64.0f, 139.0f, 154.0f};
    const float sentinel[5] = {-1.0f, -2.0f, -3.0f, -4.0f, -5.0f};
    float output[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ml_backend backend;
    ml_device_buffer a;
    ml_device_buffer b;
    ml_device_buffer c;
    ml_device_buffer partial_alias;
    ml_backend_kind kinds[2] = {ML_BACKEND_KIND_CPU, ML_BACKEND_KIND_MOCK};
    size_t kind_index;

    for (kind_index = 0u; kind_index < 2u; ++kind_index) {
        ml_backend_empty(&backend);
        ml_device_buffer_empty(&a);
        ml_device_buffer_empty(&b);
        ml_device_buffer_empty(&c);
        CHECK(ml_backend_init(&backend, kinds[kind_index], 0) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_device_buffer_alloc(&backend, sizeof(a_values), &a) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_device_buffer_alloc(&backend, sizeof(b_values), &b) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_device_buffer_alloc(&backend, sizeof(sentinel), &c) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_copy_to_device(&backend,
                                        &a,
                                        0u,
                                        a_values,
                                        sizeof(a_values)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_copy_to_device(&backend,
                                        &b,
                                        0u,
                                        b_values,
                                        sizeof(b_values)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_copy_to_device(&backend,
                                        &c,
                                        0u,
                                        sentinel,
                                        sizeof(sentinel)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_gemm_f32(&backend, &a, &b, &c, 2u, 2u, 3u) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_copy_to_host(&backend,
                                      output,
                                      &c,
                                      0u,
                                      sizeof(output)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(memcmp(output, expected, sizeof(expected)) == 0);
        CHECK(output[4] == sentinel[4]);

        CHECK(ml_backend_copy_to_device(&backend,
                                        &c,
                                        0u,
                                        sentinel,
                                        sizeof(sentinel)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_gemm_f32(&backend, &a, &b, &c, 0u, 2u, 3u) ==
              ML_BACKEND_STATUS_INVALID_ARGUMENT);
        CHECK(ml_backend_gemm_f32(&backend,
                                  &a,
                                  &b,
                                  &c,
                                  SIZE_MAX,
                                  2u,
                                  3u) == ML_BACKEND_STATUS_OVERFLOW);
        CHECK(ml_backend_gemm_f32(&backend, &a, &b, &a, 2u, 2u, 3u) ==
              ML_BACKEND_STATUS_INVALID_ARGUMENT);
        partial_alias = a;
        partial_alias._handle =
            (unsigned char*)a._handle + sizeof(float);
        partial_alias.size_bytes = sizeof(a_values) - sizeof(float);
        CHECK(ml_backend_gemm_f32(&backend,
                                  &a,
                                  &b,
                                  &partial_alias,
                                  2u,
                                  2u,
                                  3u) ==
              ML_BACKEND_STATUS_INVALID_ARGUMENT);
        CHECK(ml_backend_copy_to_host(&backend,
                                      output,
                                      &c,
                                      0u,
                                      sizeof(output)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(memcmp(output, sentinel, sizeof(sentinel)) == 0);

        a_values[0] = NAN;
        CHECK(ml_backend_copy_to_device(&backend,
                                        &a,
                                        0u,
                                        a_values,
                                        sizeof(a_values)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_gemm_f32(&backend, &a, &b, &c, 2u, 2u, 3u) ==
              ML_BACKEND_STATUS_INVALID_STATE);
        a_values[0] = FLT_MAX;
        b_values[0] = 2.0f;
        CHECK(ml_backend_copy_to_device(&backend,
                                        &a,
                                        0u,
                                        a_values,
                                        sizeof(a_values)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_copy_to_device(&backend,
                                        &b,
                                        0u,
                                        b_values,
                                        sizeof(b_values)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_gemm_f32(&backend, &a, &b, &c, 2u, 2u, 3u) ==
              ML_BACKEND_STATUS_INVALID_STATE);
        a_values[0] = 1.0f;
        b_values[0] = 7.0f;
        CHECK(ml_backend_copy_to_device(&backend,
                                        &a,
                                        0u,
                                        a_values,
                                        sizeof(a_values)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_copy_to_device(&backend,
                                        &b,
                                        0u,
                                        b_values,
                                        sizeof(b_values)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_copy_to_host(&backend,
                                      output,
                                      &c,
                                      0u,
                                      sizeof(output)) ==
              ML_BACKEND_STATUS_OK);
        CHECK(memcmp(output, sentinel, sizeof(sentinel)) == 0);

        if (kinds[kind_index] == ML_BACKEND_KIND_MOCK) {
            CHECK(ml_backend_mock_set_fault(&backend,
                                            ML_BACKEND_MOCK_FAIL_ALLOCATION,
                                            1u) == ML_BACKEND_STATUS_OK);
            CHECK(ml_backend_gemm_f32(&backend,
                                      &a,
                                      &b,
                                      &c,
                                      2u,
                                      2u,
                                      3u) ==
                  ML_BACKEND_STATUS_OUT_OF_MEMORY);
            CHECK(ml_backend_mock_set_fault(&backend,
                                            ML_BACKEND_MOCK_FAIL_GEMM,
                                            1u) == ML_BACKEND_STATUS_OK);
            CHECK(ml_backend_gemm_f32(&backend,
                                      &a,
                                      &b,
                                      &c,
                                      2u,
                                      2u,
                                      3u) ==
                  ML_BACKEND_STATUS_DEVICE_ERROR);
            CHECK(ml_backend_mock_reset_faults(&backend) ==
                  ML_BACKEND_STATUS_OK);
            CHECK(ml_backend_copy_to_host(&backend,
                                          output,
                                          &c,
                                          0u,
                                          sizeof(output)) ==
                  ML_BACKEND_STATUS_OK);
            CHECK(memcmp(output, sentinel, sizeof(sentinel)) == 0);
        }
        CHECK(ml_device_buffer_free(&backend, &c) == ML_BACKEND_STATUS_OK);
        CHECK(ml_device_buffer_free(&backend, &b) == ML_BACKEND_STATUS_OK);
        CHECK(ml_device_buffer_free(&backend, &a) == ML_BACKEND_STATUS_OK);
        CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);
    }
    return 1;
}

int main(void) {
    if (!test_status_and_size_contracts() ||
        !test_enumeration_and_explicit_selection() ||
        !test_cpu_buffer_ownership_and_roundtrip() ||
        !test_mock_failures_preserve_state() ||
        !test_cpu_and_mock_gemm_contracts()) return 1;
    (void)puts("SC1 BACKEND BOUNDARY RESULT: PASS");
    return 0;
}
