#include "ml_backend_internal.h"

ml_backend_status ml_backend_cuda_device_count(size_t* out_count) {
    (void)out_count;
    return ML_BACKEND_STATUS_UNAVAILABLE;
}

ml_backend_status ml_backend_cuda_device_info(
    int device_index,
    ml_backend_device_info* out_info) {
    (void)device_index;
    (void)out_info;
    return ML_BACKEND_STATUS_UNAVAILABLE;
}

ml_backend_status ml_backend_cuda_init(ml_backend* staged_backend,
                                       int device_index) {
    (void)staged_backend;
    (void)device_index;
    return ML_BACKEND_STATUS_UNAVAILABLE;
}

ml_backend_status ml_backend_cuda_test_fail_next_gemm(ml_backend* backend) {
    (void)backend;
    return ML_BACKEND_STATUS_UNAVAILABLE;
}

ml_backend_status ml_backend_cuda_test_fail_next_model_operation(
    ml_backend* backend,
    ml_backend_mock_operation operation) {
    (void)backend;
    (void)operation;
    return ML_BACKEND_STATUS_UNAVAILABLE;
}

ml_backend_status ml_backend_cuda_test_fail_next_temporary_allocation(
    ml_backend* backend,
    size_t occurrence) {
    (void)backend;
    (void)occurrence;
    return ML_BACKEND_STATUS_UNAVAILABLE;
}
