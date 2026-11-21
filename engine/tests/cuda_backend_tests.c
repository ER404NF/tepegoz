#include "ml_backend.h"
#include "ml_backend_internal.h"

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
                          "CUDA backend test failed at %s:%d: %s\n",        \
                          __FILE__,                                           \
                          __LINE__,                                           \
                          #condition);                                        \
            return 0;                                                         \
        }                                                                     \
    } while (0)

static const float k_absolute_tolerance = 1.0e-5f;
static const float k_relative_tolerance = 1.0e-5f;

static int nearly_equal(float actual, float expected) {
    float difference = fabsf(actual - expected);
    float scale = fabsf(expected);
    return difference <=
           k_absolute_tolerance + k_relative_tolerance * scale;
}

static int test_physical_identity_and_roundtrip(int test_allocation_failure) {
    ml_backend backend;
    ml_backend_device_info info;
    ml_backend_device_info sentinel;
    ml_backend_device_info preserved;
    ml_device_buffer buffer;
    ml_device_buffer oversized;
    unsigned char input[257];
    unsigned char output[257];
    size_t count = 0u;
    size_t index;
    ml_backend_status allocation_status;

    memset(&sentinel, 0xa5, sizeof(sentinel));
    preserved = sentinel;
    info = sentinel;
    ml_backend_empty(&backend);
    ml_device_buffer_empty(&buffer);
    ml_device_buffer_empty(&oversized);
    CHECK(ml_backend_device_count(ML_BACKEND_KIND_CUDA, &count) ==
          ML_BACKEND_STATUS_OK);
    CHECK(count > 0u && count <= (size_t)INT_MAX);
    CHECK(ml_backend_device_info_at(ML_BACKEND_KIND_CUDA, 0, &info) ==
          ML_BACKEND_STATUS_OK);
    CHECK(info.name[0] != '\0');
    CHECK(info.total_memory_bytes > 0u);
    CHECK(info.compute_capability_major > 0);
    CHECK((info.precision_flags & ML_BACKEND_PRECISION_FP32) != 0u);
    CHECK(ml_backend_device_info_at(ML_BACKEND_KIND_CUDA,
                                    (int)count,
                                    &sentinel) ==
          ML_BACKEND_STATUS_INVALID_DEVICE);
    CHECK(memcmp(&sentinel, &preserved, sizeof(sentinel)) == 0);

    CHECK(ml_backend_init(&backend, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_identity(&backend, &info) == ML_BACKEND_STATUS_OK);
    CHECK(info.kind == ML_BACKEND_KIND_CUDA);
    CHECK(info.device_index == 0);
    if (test_allocation_failure) {
        allocation_status = ml_device_buffer_alloc(&backend,
                                                    SIZE_MAX,
                                                    &oversized);
        if (allocation_status != ML_BACKEND_STATUS_OUT_OF_MEMORY)
            (void)fprintf(stderr,
                          "oversized cudaMalloc mapped to %s\n",
                          ml_backend_status_to_string(allocation_status));
        CHECK(allocation_status == ML_BACKEND_STATUS_OUT_OF_MEMORY);
        CHECK(ml_device_buffer_is_empty(&oversized));
    }

    for (index = 0u; index < sizeof(input); ++index)
        input[index] = (unsigned char)((index * 37u + 11u) & 0xffu);
    memset(output, 0, sizeof(output));
    CHECK(ml_device_buffer_alloc(&backend, sizeof(input), &buffer) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&backend,
                                    &buffer,
                                    0u,
                                    input,
                                    sizeof(input)) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_synchronize(&backend) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_host(&backend,
                                  output,
                                  &buffer,
                                  0u,
                                  sizeof(output)) == ML_BACKEND_STATUS_OK);
    CHECK(memcmp(input, output, sizeof(input)) == 0);
    CHECK(ml_device_buffer_free(&backend, &buffer) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&backend) == ML_BACKEND_STATUS_OK);

    (void)printf("CUDA DEVICE: %s; compute capability %d.%d; memory %zu bytes\n",
                 info.name,
                 info.compute_capability_major,
                 info.compute_capability_minor,
                 info.total_memory_bytes);
    (void)puts("CUDA BYTE ROUNDTRIP: PASS (257 bytes, exact)");
    return 1;
}

static int allocate_matrix(ml_backend* backend,
                           const float* values,
                           size_t value_count,
                           ml_device_buffer* out_buffer) {
    size_t size_bytes;
    CHECK(ml_backend_buffer_size(value_count,
                                 sizeof(float),
                                 &size_bytes) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_alloc(backend, size_bytes, out_buffer) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(backend,
                                    out_buffer,
                                    0u,
                                    values,
                                    size_bytes) == ML_BACKEND_STATUS_OK);
    return 1;
}

static int test_cublaslt_gemm_against_cpu(void) {
    float a_values[6] = {1.25f, -2.0f, 0.5f,
                         3.0f, 0.25f, -1.0f};
    float b_values[6] = {2.0f, -1.0f,
                         0.5f, 4.0f,
                         -3.0f, 2.0f};
    const float known_answer[4] = {0.0f, -8.25f, 9.125f, -4.0f};
    const float sentinel[5] = {
        101.0f, 102.0f, 103.0f, 104.0f, 105.0f
    };
    float cpu_result[5];
    float gpu_result[5];
    ml_backend cpu;
    ml_backend gpu;
    ml_device_buffer cpu_a;
    ml_device_buffer cpu_b;
    ml_device_buffer cpu_c;
    ml_device_buffer gpu_a;
    ml_device_buffer gpu_b;
    ml_device_buffer gpu_c;
    size_t index;

    ml_backend_empty(&cpu);
    ml_backend_empty(&gpu);
    ml_device_buffer_empty(&cpu_a);
    ml_device_buffer_empty(&cpu_b);
    ml_device_buffer_empty(&cpu_c);
    ml_device_buffer_empty(&gpu_a);
    ml_device_buffer_empty(&gpu_b);
    ml_device_buffer_empty(&gpu_c);
    CHECK(ml_backend_init(&cpu, ML_BACKEND_KIND_CPU, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_init(&gpu, ML_BACKEND_KIND_CUDA, 0) ==
          ML_BACKEND_STATUS_OK);
    CHECK(allocate_matrix(&cpu, a_values, 6u, &cpu_a));
    CHECK(allocate_matrix(&cpu, b_values, 6u, &cpu_b));
    CHECK(allocate_matrix(&cpu, sentinel, 5u, &cpu_c));
    CHECK(allocate_matrix(&gpu, a_values, 6u, &gpu_a));
    CHECK(allocate_matrix(&gpu, b_values, 6u, &gpu_b));
    CHECK(allocate_matrix(&gpu, sentinel, 5u, &gpu_c));

    CHECK(ml_backend_gemm_f32(&cpu,
                              &cpu_a,
                              &cpu_b,
                              &cpu_c,
                              2u,
                              2u,
                              3u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_gemm_f32(&gpu,
                              &gpu_a,
                              &gpu_b,
                              &gpu_c,
                              2u,
                              2u,
                              3u) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_host(&cpu,
                                  cpu_result,
                                  &cpu_c,
                                  0u,
                                  sizeof(cpu_result)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_host(&gpu,
                                  gpu_result,
                                  &gpu_c,
                                  0u,
                                  sizeof(gpu_result)) ==
          ML_BACKEND_STATUS_OK);
    for (index = 0u; index < 4u; ++index) {
        CHECK(nearly_equal(cpu_result[index], known_answer[index]));
        CHECK(nearly_equal(gpu_result[index], known_answer[index]));
        CHECK(nearly_equal(gpu_result[index], cpu_result[index]));
    }
    CHECK(cpu_result[4] == sentinel[4]);
    CHECK(gpu_result[4] == sentinel[4]);

    CHECK(ml_backend_copy_to_device(&gpu,
                                    &gpu_c,
                                    0u,
                                    sentinel,
                                    sizeof(sentinel)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_gemm_f32(&gpu,
                              &gpu_a,
                              &gpu_b,
                              &gpu_c,
                              0u,
                              2u,
                              3u) == ML_BACKEND_STATUS_INVALID_ARGUMENT);
    a_values[0] = NAN;
    CHECK(ml_backend_copy_to_device(&gpu,
                                    &gpu_a,
                                    0u,
                                    a_values,
                                    sizeof(a_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_gemm_f32(&gpu,
                              &gpu_a,
                              &gpu_b,
                              &gpu_c,
                              2u,
                              2u,
                              3u) == ML_BACKEND_STATUS_INVALID_STATE);
    a_values[0] = FLT_MAX;
    b_values[0] = 2.0f;
    CHECK(ml_backend_copy_to_device(&gpu,
                                    &gpu_a,
                                    0u,
                                    a_values,
                                    sizeof(a_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu,
                                    &gpu_b,
                                    0u,
                                    b_values,
                                    sizeof(b_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_gemm_f32(&gpu,
                              &gpu_a,
                              &gpu_b,
                              &gpu_c,
                              2u,
                              2u,
                              3u) == ML_BACKEND_STATUS_INVALID_STATE);
    a_values[0] = 1.25f;
    b_values[0] = 2.0f;
    CHECK(ml_backend_copy_to_device(&gpu,
                                    &gpu_a,
                                    0u,
                                    a_values,
                                    sizeof(a_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_copy_to_device(&gpu,
                                    &gpu_b,
                                    0u,
                                    b_values,
                                    sizeof(b_values)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_cuda_test_fail_next_temporary_allocation(&gpu, 2u) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_gemm_f32(&gpu,
                              &gpu_a,
                              &gpu_b,
                              &gpu_c,
                              2u,
                              2u,
                              3u) == ML_BACKEND_STATUS_OUT_OF_MEMORY);
    CHECK(ml_backend_cuda_test_fail_next_gemm(&gpu) ==
          ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_gemm_f32(&gpu,
                              &gpu_a,
                              &gpu_b,
                              &gpu_c,
                              2u,
                              2u,
                              3u) == ML_BACKEND_STATUS_DEVICE_ERROR);
    CHECK(ml_backend_copy_to_host(&gpu,
                                  gpu_result,
                                  &gpu_c,
                                  0u,
                                  sizeof(gpu_result)) ==
          ML_BACKEND_STATUS_OK);
    CHECK(memcmp(gpu_result, sentinel, sizeof(sentinel)) == 0);
    CHECK(ml_backend_gemm_f32(&gpu,
                              &gpu_a,
                              &gpu_b,
                              &gpu_c,
                              2u,
                              2u,
                              3u) == ML_BACKEND_STATUS_OK);

    CHECK(ml_device_buffer_free(&gpu, &gpu_c) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_b) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&gpu, &gpu_a) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_c) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_b) == ML_BACKEND_STATUS_OK);
    CHECK(ml_device_buffer_free(&cpu, &cpu_a) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&gpu) == ML_BACKEND_STATUS_OK);
    CHECK(ml_backend_free(&cpu) == ML_BACKEND_STATUS_OK);

    (void)printf("CUBLASLT FP32 GEMM: PASS; abs_tol=%g rel_tol=%g\n",
                 (double)k_absolute_tolerance,
                 (double)k_relative_tolerance);
    return 1;
}

int main(int argc, char** argv) {
    int test_allocation_failure = 1;
    if (argc == 2 && strcmp(argv[1], "--sanitizer") == 0)
        test_allocation_failure = 0;
    else if (argc != 1) {
        (void)fprintf(stderr, "usage: cuda_backend_tests [--sanitizer]\n");
        return 2;
    }
    if (!test_physical_identity_and_roundtrip(test_allocation_failure) ||
        !test_cublaslt_gemm_against_cpu()) return 1;
    (void)puts("SC1 PHYSICAL CUDA RESULT: PASS");
    return 0;
}
