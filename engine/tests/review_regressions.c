#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "top_matrix.h"
#include "top_tensor.h"
#include "top_vector.h"

#define CHECK(condition) do { if (!(condition)) { fprintf(stderr, "Review regression failed at line %d: %s\n", __LINE__, #condition); return 0; } } while (0)

static int container_tests(void) {
    double data[] = {1, 2, 3, 4, 5};
    const double original[] = {1, 2, 3, 4, 5};
    const double shifted[] = {1, 1, 2, 3, 4};
    top_vector a = {4, data}, b = {4, data + 1};
    top_matrix ma = {2, 2, data}, mb = {2, 2, data + 1};
    CHECK(top_vector_copy(&b, &a) && memcmp(data, shifted, sizeof(data)) == 0);
    memcpy(data, original, sizeof(data));
    CHECK(!top_vector_add_inplace(&b, &a));
    CHECK(!top_vector_sub_inplace(&a, &b));
    CHECK(!top_vector_hadamard_inplace(&b, &a));
    CHECK(!top_vector_axpy(&b, 2, &a));
    CHECK(!top_vector_swap(&a, &b) && memcmp(data, original, sizeof(data)) == 0);
    b.data = data;
    CHECK(!top_vector_swap(&a, &b));
    CHECK(top_vector_add_inplace(&a, &b) && data[0] == 2 && data[3] == 8);
    memcpy(data, original, sizeof(data));
    CHECK(top_matrix_copy(&mb, &ma) && memcmp(data, shifted, sizeof(data)) == 0);
    memcpy(data, original, sizeof(data));
    CHECK(!top_matrix_add_inplace(&mb, &ma) && !top_matrix_sub_inplace(&ma, &mb));
    CHECK(!top_matrix_swap(&ma, &mb) && memcmp(data, original, sizeof(data)) == 0);
    mb.data = data;
    CHECK(!top_matrix_swap(&ma, &mb));
    CHECK(top_matrix_sub_inplace(&ma, &mb) && data[0] == 0 && data[3] == 0);
    return 1;
}

static int ordering_tests(void) {
    double data[] = {NAN, 1, 2};
    double saved[3];
    top_vector v = {3, data};
    top_vector large;
    size_t i;
    memcpy(saved, data, sizeof(data));
    CHECK(!top_vector_is_sorted_nondecreasing(&v) && !top_vector_is_sorted_nonincreasing(&v));
    CHECK(!top_vector_is_strictly_increasing(&v) && !top_vector_is_strictly_decreasing(&v));
    CHECK(!top_vector_is_monotonic(&v));
    CHECK(!top_vector_sort_ascending_inplace(&v) && !top_vector_sort_descending_inplace(&v));
    CHECK(memcmp(saved, data, sizeof(data)) == 0);
    v.length = 1;
    CHECK(!top_vector_is_sorted_nondecreasing(&v) && !top_vector_is_strictly_decreasing(&v));
    data[0] = INFINITY;
    CHECK(!top_vector_sort_ascending_inplace(&v) && !top_vector_all_unique_exact(&v));
    top_vector_set_empty(&large);
    CHECK(top_vector_create(&large, 20000));
    for (i = 0; i < large.length; ++i) large.data[i] = (double)((i * 7919u) % large.length);
    CHECK(top_vector_all_unique_exact(&large));
    CHECK(top_vector_sort_ascending_inplace(&large));
    for (i = 0; i < large.length; ++i) CHECK(large.data[i] == (double)i);
    CHECK(top_vector_sort_descending_inplace(&large) && top_vector_is_strictly_decreasing(&large));
    large.data[large.length - 1] = large.data[0];
    CHECK(top_vector_any_duplicates_exact(&large) && !top_vector_all_unique_exact(&large));
    top_vector_destroy(&large);
    return 1;
}

static int metric_tests(void) {
    double data[] = {DBL_MIN, 0, 1, DBL_MAX};
    top_matrix m = {2, 2, data};
    double lift, result, expected;
    double weights[3], total;
    double matrix[] = {2, 1, 0, 1, 3, 1, 0, 1, 4};
    top_matrix normal = {3, 3, matrix};
    size_t i, j;
    CHECK(top_matrix_confusion_counts_are_valid(&m));
    CHECK(top_matrix_confusion_lift_for_class(&m, 0, &lift) && isfinite(lift) && lift / DBL_MAX > 0.999999999999);
    data[2] = 0;
    CHECK(top_matrix_confusion_lift_for_class(&m, 0, &lift) && isinf(lift) && lift > 0);
    data[0] = 1; data[1] = -0.5; data[2] = 0; data[3] = 1;
    CHECK(!top_matrix_confusion_counts_are_valid(&m));
    CHECK(top_matrix_confusion_accuracy(&m, &result) && result > 1); /* Signed support preserved. */
    for (j = 0; j < 2; ++j) {
        if (j) matrix[1] = -0.5;
        total = 0;
        for (i = 0; i < 3; ++i) { weights[i] = matrix[i*3] + matrix[i*3+1] + matrix[i*3+2]; total += weights[i]; }
        expected = 0;
        for (i = 0; i < 3; ++i) { CHECK(top_matrix_confusion_detection_rate_for_class(&normal, i, &result)); expected += weights[i] * result; }
        CHECK(top_matrix_confusion_weighted_detection_rate(&normal, &result) && fabs(result - expected / total) < 1e-12);
        expected = 0;
        for (i = 0; i < 3; ++i) { CHECK(top_matrix_confusion_detection_prevalence_for_class(&normal, i, &result)); expected += weights[i] * result; }
        CHECK(top_matrix_confusion_weighted_detection_prevalence(&normal, &result) && fabs(result - expected / total) < 1e-12);
        expected = 0;
        for (i = 0; i < 3; ++i) { CHECK(top_matrix_confusion_prevalence_for_class(&normal, i, &result)); expected += weights[i] * result; }
        CHECK(top_matrix_confusion_weighted_prevalence(&normal, &result) && fabs(result - expected / total) < 1e-12);
    }
    return 1;
}

static int workspace_tests(void) {
    f32 qv[] = {1, 0, 0, 1, 1, 1}, kv[] = {0, 1, 1, 0, 1, 1}, vv[] = {1, 2, 3};
    f32 ov[3], ref[3], doutv[] = {0.2f, -0.1f, 0.3f};
    f32 dqv[6], dkv[6], dvv[3], rqv[6], rkv[6], rvv[3];
    mat_t q = {.data = qv, .rows = 3, .cols = 2}, k = {.data = kv, .rows = 3, .cols = 2}, v = {.data = vv, .rows = 3, .cols = 1};
    mat_t out = {.data = ov, .rows = 3, .cols = 1}, reference = {.data = ref, .rows = 3, .cols = 1}, dout = {.data = doutv, .rows = 3, .cols = 1};
    mat_t dq = {.data = dqv, .rows = 3, .cols = 2}, dk = {.data = dkv, .rows = 3, .cols = 2}, dv = {.data = dvv, .rows = 3, .cols = 1};
    mat_t rq = {.data = rqv, .rows = 3, .cols = 2}, rk = {.data = rkv, .rows = 3, .cols = 2}, rv = {.data = rvv, .rows = 3, .cols = 1};
    mat_attention_workspace ws;
    f32* allocation;
    int iteration;
    CHECK(mat_attention_workspace_init(&ws, 3, 2, 1) == ML_STATUS_OK);
    allocation = ws.attn.data;
    CHECK(mat_causal_self_attention_backward_with_workspace(dq, dk, dv, q, k, v, dout, &ws, 1) == ML_STATUS_INVALID_STATE);
    for (iteration = 0; iteration < 4; ++iteration) {
        qv[0] += 0.1f;
        CHECK(mat_causal_self_attention_with_workspace(out, q, k, v, &ws) == ML_STATUS_OK);
        CHECK(mat_causal_self_attention(reference, q, k, v) == ML_STATUS_OK && memcmp(ov, ref, sizeof(ov)) == 0);
        CHECK(mat_causal_self_attention_backward_with_workspace(dq, dk, dv, q, k, v, dout, &ws, 1) == ML_STATUS_OK);
        CHECK(mat_causal_self_attention_backward(rq, rk, rv, q, k, v, dout) == ML_STATUS_OK);
        CHECK(memcmp(dqv, rqv, sizeof(dqv)) == 0 && memcmp(dkv, rkv, sizeof(dkv)) == 0 && memcmp(dvv, rvv, sizeof(dvv)) == 0);
        CHECK(ws.attn.data == allocation);
    }
    CHECK(mat_causal_self_attention_with_workspace(ws.dv, q, k, v, &ws) == ML_STATUS_INVALID_ARGUMENT);
    mat_attention_workspace_free(&ws);
    mat_attention_workspace_free(&ws);
    return 1;
}

int main(void) {
    if (!container_tests() || !ordering_tests() || !metric_tests() || !workspace_tests()) return 1;
    puts("Container, ordering, metric and workspace regressions: PASS");
    return 0;
}
