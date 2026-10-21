#include "top_tensor_test.h"

#include <float.h>
#include <math.h>
#include <stdio.h>

#include "ml_console.h"
#include "top_tensor.h"

static int near_f32(f32 a, f32 b) {
    return fabs((double)a - (double)b) < 1e-5;
}

static ml_status top_tensor_test_alloc_free(void) {
    mat_t m = mat_alloc(2, 3);

    if (m.data == NULL || m.rows != 2 || m.cols != 3) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_free(&m);

    if (m.data != NULL || m.rows != 0 || m.cols != 0) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_zero_fill_copy(void) {
    mat_t a = mat_alloc(2, 2);
    mat_t b = mat_alloc(2, 2);

    if (a.data == NULL || b.data == NULL) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    mat_fill(a, 3.0f);

    if (!near_f32(a.data[0], 3.0f) ||
        !near_f32(a.data[1], 3.0f) ||
        !near_f32(a.data[2], 3.0f) ||
        !near_f32(a.data[3], 3.0f)) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    if (mat_copy(b, a) != ML_STATUS_OK) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(b.data[0], 3.0f) ||
        !near_f32(b.data[1], 3.0f) ||
        !near_f32(b.data[2], 3.0f) ||
        !near_f32(b.data[3], 3.0f)) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    mat_zero(b);

    if (!near_f32(b.data[0], 0.0f) ||
        !near_f32(b.data[1], 0.0f) ||
        !near_f32(b.data[2], 0.0f) ||
        !near_f32(b.data[3], 0.0f)) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&b);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_matmul_known_answer(void) {
    mat_t a = mat_alloc(2, 3);
    mat_t b = mat_alloc(3, 2);
    mat_t y = mat_alloc(2, 2);

    if (a.data == NULL || b.data == NULL || y.data == NULL) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    /*
     * A = [[1, 2, 3],
     *      [4, 5, 6]]
     */
    a.data[0] = 1.0f;
    a.data[1] = 2.0f;
    a.data[2] = 3.0f;
    a.data[3] = 4.0f;
    a.data[4] = 5.0f;
    a.data[5] = 6.0f;

    /*
     * B = [[7,  8],
     *      [9, 10],
     *      [11,12]]
     */
    b.data[0] = 7.0f;
    b.data[1] = 8.0f;
    b.data[2] = 9.0f;
    b.data[3] = 10.0f;
    b.data[4] = 11.0f;
    b.data[5] = 12.0f;

    if (mat_matmul(y, a, b) != ML_STATUS_OK) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    /*
     * Expected:
     * [[58, 64],
     *  [139,154]]
     */
    if (!near_f32(y.data[0], 58.0f) ||
        !near_f32(y.data[1], 64.0f) ||
        !near_f32(y.data[2], 139.0f) ||
        !near_f32(y.data[3], 154.0f)) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&b);
    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_relu_known_answer(void) {
    mat_t y = mat_alloc(1, 4);

    if (y.data == NULL) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    y.data[0] = -2.0f;
    y.data[1] = -0.5f;
    y.data[2] = 0.0f;
    y.data[3] = 3.0f;

    mat_relu_inplace(y);

    if (!near_f32(y.data[0], 0.0f) ||
        !near_f32(y.data[1], 0.0f) ||
        !near_f32(y.data[2], 0.0f) ||
        !near_f32(y.data[3], 3.0f)) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_bias_rowwise(void) {
    mat_t y = mat_alloc(2, 3);
    f32 bias[3];

    if (y.data == NULL) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    y.data[0] = 1.0f;
    y.data[1] = 2.0f;
    y.data[2] = 3.0f;
    y.data[3] = 4.0f;
    y.data[4] = 5.0f;
    y.data[5] = 6.0f;

    bias[0] = 10.0f;
    bias[1] = 20.0f;
    bias[2] = 30.0f;

    if (mat_add_bias_rowwise(y, bias) != ML_STATUS_OK) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    /*
     * Expected:
     * [[11, 22, 33],
     *  [14, 25, 36]]
     */
    if (!near_f32(y.data[0], 11.0f) ||
        !near_f32(y.data[1], 22.0f) ||
        !near_f32(y.data[2], 33.0f) ||
        !near_f32(y.data[3], 14.0f) ||
        !near_f32(y.data[4], 25.0f) ||
        !near_f32(y.data[5], 36.0f)) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_stats_and_finite(void) {
    f32 good[3];
    f32 bad[3];
    stats_t s;

    good[0] = 1.0f;
    good[1] = 2.0f;
    good[2] = 3.0f;

    bad[0] = 1.0f;
    bad[1] = NAN;
    bad[2] = 3.0f;

    s = stats_f32(good, 3u);

    if (s.min != 1.0 || s.max != 3.0 || s.mean != 2.0) {
        return ML_STATUS_ERROR;
    }

    if (!all_finite_f32(good, 3u)) {
        return ML_STATUS_ERROR;
    }

    if (all_finite_f32(bad, 3u)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_shape_mismatch(void) {
    mat_t a = mat_alloc(2, 3);
    mat_t b = mat_alloc(2, 2);
    mat_t y = mat_alloc(2, 2);

    if (a.data == NULL || b.data == NULL || y.data == NULL) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    /*
     * Invalid because A is 2x3 and B is 2x2.
     * Inner dimensions do not match.
     */
    if (mat_matmul(y, a, b) == ML_STATUS_OK) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&b);
    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_matmul_and_transpose_reject_aliases(void) {
    mat_t a = mat_alloc(2, 2);
    mat_t b = mat_alloc(2, 2);
    f32 view_storage[5];
    mat_t view_input;
    mat_t shifted_output;

    if (a.data == NULL || b.data == NULL) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    a.data[0] = 1.0f;
    a.data[1] = 2.0f;
    a.data[2] = 3.0f;
    a.data[3] = 4.0f;
    b.data[0] = 5.0f;
    b.data[1] = 6.0f;
    b.data[2] = 7.0f;
    b.data[3] = 8.0f;

    view_storage[0] = 1.0f;
    view_storage[1] = 2.0f;
    view_storage[2] = 3.0f;
    view_storage[3] = 4.0f;
    view_storage[4] = 5.0f;
    view_input.data = &view_storage[0];
    view_input.rows = 2;
    view_input.cols = 2;
    shifted_output.data = &view_storage[1];
    shifted_output.rows = 2;
    shifted_output.cols = 2;

    if (mat_matmul(a, a, b) != ML_STATUS_INVALID_ARGUMENT ||
        mat_matmul(b, a, b) != ML_STATUS_INVALID_ARGUMENT ||
        mat_transpose(a, a) != ML_STATUS_INVALID_ARGUMENT ||
        mat_matmul(shifted_output, view_input, b) != ML_STATUS_INVALID_ARGUMENT ||
        mat_transpose(shifted_output, view_input) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(a.data[0], 1.0f) || !near_f32(a.data[3], 4.0f) ||
        !near_f32(b.data[0], 5.0f) || !near_f32(b.data[3], 8.0f) ||
        !near_f32(view_storage[1], 2.0f) || !near_f32(view_storage[4], 5.0f)) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&b);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_matmul_rejects_nonfinite_atomically(void) {
    mat_t a = mat_alloc(2, 2);
    mat_t b = mat_alloc(2, 2);
    mat_t y = mat_alloc(2, 2);

    if (a.data == NULL || b.data == NULL || y.data == NULL) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_fill(a, 1.0f);
    mat_fill(b, 2.0f);
    mat_fill(y, 7.0f);
    b.data[3] = NAN;

    if (mat_matmul(y, a, b) != ML_STATUS_INVALID_STATE ||
        !near_f32(y.data[0], 7.0f) || !near_f32(y.data[3], 7.0f)) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    a.data[0] = 1.0f;
    a.data[1] = 0.0f;
    a.data[2] = 0.0f;
    a.data[3] = FLT_MAX;
    b.data[0] = 1.0f;
    b.data[1] = 0.0f;
    b.data[2] = 0.0f;
    b.data[3] = 2.0f;
    if (mat_matmul(y, a, b) != ML_STATUS_INVALID_STATE ||
        !near_f32(y.data[0], 7.0f) || !near_f32(y.data[1], 7.0f) ||
        !near_f32(y.data[2], 7.0f) || !near_f32(y.data[3], 7.0f)) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&b);
    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_transpose_known_answer(void) {
    mat_t a = mat_alloc(2, 3);
    mat_t at = mat_alloc(3, 2);

    if (a.data == NULL || at.data == NULL) {
        mat_free(&a);
        mat_free(&at);
        return ML_STATUS_ERROR;
    }

    /*
     * A = [[1, 2, 3],
     *      [4, 5, 6]]
     *
     * A^T = [[1, 4],
     *        [2, 5],
     *        [3, 6]]
     */
    a.data[0] = 1.0f;
    a.data[1] = 2.0f;
    a.data[2] = 3.0f;
    a.data[3] = 4.0f;
    a.data[4] = 5.0f;
    a.data[5] = 6.0f;

    if (mat_transpose(at, a) != ML_STATUS_OK) {
        mat_free(&a);
        mat_free(&at);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(at.data[0], 1.0f) ||
        !near_f32(at.data[1], 4.0f) ||
        !near_f32(at.data[2], 2.0f) ||
        !near_f32(at.data[3], 5.0f) ||
        !near_f32(at.data[4], 3.0f) ||
        !near_f32(at.data[5], 6.0f)) {
        mat_free(&a);
        mat_free(&at);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&at);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_transpose_shape_mismatch(void) {
    mat_t a = mat_alloc(2, 3);
    mat_t bad_dst = mat_alloc(2, 3);

    if (a.data == NULL || bad_dst.data == NULL) {
        mat_free(&a);
        mat_free(&bad_dst);
        return ML_STATUS_ERROR;
    }

    /* bad_dst should be 3x2 to receive the transpose of a 2x3 matrix. */
    if (mat_transpose(bad_dst, a) == ML_STATUS_OK) {
        mat_free(&a);
        mat_free(&bad_dst);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&bad_dst);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_uniform_row(void) {
    mat_t y = mat_alloc(1, 3);

    if (y.data == NULL) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    /* Equal logits must produce an exactly uniform distribution. */
    y.data[0] = 5.0f;
    y.data[1] = 5.0f;
    y.data[2] = 5.0f;

    if (mat_softmax_rowwise_inplace(y) != ML_STATUS_OK) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(y.data[0], 1.0f / 3.0f) ||
        !near_f32(y.data[1], 1.0f / 3.0f) ||
        !near_f32(y.data[2], 1.0f / 3.0f)) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_sums_to_one(void) {
    mat_t y = mat_alloc(2, 4);
    int r;
    int c;

    if (y.data == NULL) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    y.data[0] = 1.0f;
    y.data[1] = -2.0f;
    y.data[2] = 0.5f;
    y.data[3] = 3.0f;
    y.data[4] = 100.0f;
    y.data[5] = 100.0f;
    y.data[6] = 100.0f;
    y.data[7] = 100.0f;

    if (mat_softmax_rowwise_inplace(y) != ML_STATUS_OK) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    for (r = 0; r < y.rows; ++r) {
        double sum = 0.0;

        for (c = 0; c < y.cols; ++c) {
            const f32 v = y.data[(size_t)r * (size_t)y.cols + (size_t)c];

            if (v < 0.0f || v > 1.0f) {
                mat_free(&y);
                return ML_STATUS_ERROR;
            }

            sum += (double)v;
        }

        if (fabs(sum - 1.0) > 1e-4) {
            mat_free(&y);
            return ML_STATUS_ERROR;
        }
    }

    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_backward_known_answer(void) {
    mat_t y = mat_alloc(1, 3);
    mat_t dy = mat_alloc(1, 3);
    mat_t dx = mat_alloc(1, 3);

    if (y.data == NULL || dy.data == NULL || dx.data == NULL) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    /*
     * y = [0.2, 0.3, 0.5] (a valid row distribution), dy = [1, 2, 3].
     * row_dot = 0.2*1 + 0.3*2 + 0.5*3 = 2.3
     * dx = y * (dy - row_dot)
     *    = [0.2*(1-2.3), 0.3*(2-2.3), 0.5*(3-2.3)]
     *    = [-0.26, -0.09, 0.35]
     */
    y.data[0] = 0.2f;
    y.data[1] = 0.3f;
    y.data[2] = 0.5f;

    dy.data[0] = 1.0f;
    dy.data[1] = 2.0f;
    dy.data[2] = 3.0f;

    if (mat_softmax_rowwise_backward(dx, y, dy) != ML_STATUS_OK) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(dx.data[0], -0.26f) || !near_f32(dx.data[1], -0.09f) || !near_f32(dx.data[2], 0.35f)) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    mat_free(&dy);
    mat_free(&dx);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_backward_rejects_invalid_args(void) {
    f32 late_y_data[4] = { 0.5f, 0.5f, 0.5f, 0.6f };
    f32 late_dy_data[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    f32 late_dx_data[4] = { 7.0f, 7.0f, 7.0f, 7.0f };
    mat_t late_y = { late_y_data, 2, 2 };
    mat_t late_dy = { late_dy_data, 2, 2 };
    mat_t late_dx = { late_dx_data, 2, 2 };
    mat_t y = mat_alloc(1, 3);
    mat_t dy = mat_alloc(1, 3);
    mat_t wrong_dy = mat_alloc(1, 2);
    mat_t dx = mat_alloc(1, 3);

    if (y.data == NULL || dy.data == NULL || wrong_dy.data == NULL || dx.data == NULL) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    if (mat_softmax_rowwise_backward(dx, y, wrong_dy) != ML_STATUS_INVALID_ARGUMENT ||
        mat_softmax_rowwise_backward(y, y, dy) != ML_STATUS_INVALID_ARGUMENT ||
        mat_softmax_rowwise_backward(dy, y, dy) != ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    mat_fill(y, 0.25f);
    mat_fill(dy, 1.0f);
    mat_fill(dx, 7.0f);
    y.data[2] = NAN;
    if (mat_softmax_rowwise_backward(dx, y, dy) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(dx.data[0], 7.0f)) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    y.data[2] = 0.25f;
    dy.data[2] = INFINITY;
    if (mat_softmax_rowwise_backward(dx, y, dy) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(dx.data[0], 7.0f)) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    dy.data[2] = 1.0f;
    y.data[0] = 0.6f;
    y.data[1] = 0.6f;
    y.data[2] = -0.2f;
    if (mat_softmax_rowwise_backward(dx, y, dy) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(dx.data[0], 7.0f) || !near_f32(dx.data[2], 7.0f)) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    if (mat_softmax_rowwise_backward(late_dx, late_y, late_dy) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(late_dx.data[0], 7.0f) || !near_f32(late_dx.data[3], 7.0f)) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    mat_free(&dy);
    mat_free(&wrong_dy);
    mat_free(&dx);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_cross_entropy_known_answer(void) {
    mat_t probs = mat_alloc(1, 3);
    uint8_t targets[1];
    f32 loss;
    f32 expected;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.7f;
    probs.data[1] = 0.2f;
    probs.data[2] = 0.1f;

    targets[0] = 0;

    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, &loss) != ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    expected = (f32)(-log(0.7));

    if (!near_f32(loss, expected)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_cross_entropy_rejects_bad_target(void) {
    mat_t probs = mat_alloc(1, 3);
    uint8_t targets[1];
    f32 loss;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.7f;
    probs.data[1] = 0.2f;
    probs.data[2] = 0.1f;

    /* Only classes 0..2 are valid for a 3-column probs matrix. */
    targets[0] = 3;

    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, &loss) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_cross_entropy_backward_known_answer(void) {
    mat_t probs = mat_alloc(1, 3);
    mat_t grad = mat_alloc(1, 3);
    uint8_t targets[1];

    if (probs.data == NULL || grad.data == NULL) {
        mat_free(&probs);
        mat_free(&grad);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.7f;
    probs.data[1] = 0.2f;
    probs.data[2] = 0.1f;

    targets[0] = 0;

    if (mat_softmax_cross_entropy_backward(probs, targets, 1u, grad) != ML_STATUS_OK) {
        mat_free(&probs);
        mat_free(&grad);
        return ML_STATUS_ERROR;
    }

    /*
     * grad = (probs - onehot(target)) / B, B = 1
     * onehot(0) = [1, 0, 0]
     * expected = [0.7 - 1, 0.2 - 0, 0.1 - 0] = [-0.3, 0.2, 0.1]
     */
    if (!near_f32(grad.data[0], -0.3f) ||
        !near_f32(grad.data[1], 0.2f) ||
        !near_f32(grad.data[2], 0.1f)) {
        mat_free(&probs);
        mat_free(&grad);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    mat_free(&grad);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_relu_backward_known_answer(void) {
    mat_t y = mat_alloc(1, 4);
    mat_t dy = mat_alloc(1, 4);
    mat_t dx = mat_alloc(1, 4);

    if (y.data == NULL || dy.data == NULL || dx.data == NULL) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    /* Post-ReLU forward output: two zeros (were <= 0), two positives. */
    y.data[0] = 0.0f;
    y.data[1] = 0.0f;
    y.data[2] = 2.0f;
    y.data[3] = 5.0f;

    dy.data[0] = 1.0f;
    dy.data[1] = 2.0f;
    dy.data[2] = 3.0f;
    dy.data[3] = 4.0f;

    if (mat_relu_backward(dx, y, dy) != ML_STATUS_OK) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    /* Gradient is zeroed wherever the forward output was zero. */
    if (!near_f32(dx.data[0], 0.0f) ||
        !near_f32(dx.data[1], 0.0f) ||
        !near_f32(dx.data[2], 3.0f) ||
        !near_f32(dx.data[3], 4.0f)) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    mat_free(&dy);
    mat_free(&dx);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_bias_grad_rowwise_known_answer(void) {
    mat_t dy = mat_alloc(2, 3);
    f32 grad[3];

    if (dy.data == NULL) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    /*
     * dy = [[1, 2, 3],
     *       [4, 5, 6]]
     * column sums = [5, 7, 9]
     */
    dy.data[0] = 1.0f;
    dy.data[1] = 2.0f;
    dy.data[2] = 3.0f;
    dy.data[3] = 4.0f;
    dy.data[4] = 5.0f;
    dy.data[5] = 6.0f;

    if (mat_bias_grad_rowwise(dy, grad) != ML_STATUS_OK) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(grad[0], 5.0f) || !near_f32(grad[1], 7.0f) || !near_f32(grad[2], 9.0f)) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    mat_free(&dy);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_axpy_inplace_known_answer(void) {
    mat_t y = mat_alloc(1, 3);
    mat_t x = mat_alloc(1, 3);

    if (y.data == NULL || x.data == NULL) {
        mat_free(&y);
        mat_free(&x);
        return ML_STATUS_ERROR;
    }

    y.data[0] = 10.0f;
    y.data[1] = 20.0f;
    y.data[2] = 30.0f;

    x.data[0] = 1.0f;
    x.data[1] = 2.0f;
    x.data[2] = 3.0f;

    /* y += -2 * x  =>  [10-2, 20-4, 30-6] = [8, 16, 24] */
    if (mat_axpy_inplace(y, -2.0f, x) != ML_STATUS_OK) {
        mat_free(&y);
        mat_free(&x);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(y.data[0], 8.0f) || !near_f32(y.data[1], 16.0f) || !near_f32(y.data[2], 24.0f)) {
        mat_free(&y);
        mat_free(&x);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    mat_free(&x);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_alloc_rejects_invalid_dims(void) {
    mat_t a = mat_alloc(0, 5);
    mat_t b = mat_alloc(5, 0);
    mat_t c = mat_alloc(-1, 5);

    if (a.data != NULL || a.rows != 0 || a.cols != 0) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&c);
        return ML_STATUS_ERROR;
    }

    if (b.data != NULL || b.rows != 0 || b.cols != 0) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&c);
        return ML_STATUS_ERROR;
    }

    if (c.data != NULL || c.rows != 0 || c.cols != 0) {
        mat_free(&a);
        mat_free(&b);
        mat_free(&c);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&b);
    mat_free(&c);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_alloc_rejects_overflow(void) {
    /* The requested element/byte count is either unrepresentable or far beyond
     * an allocatable object; it must return an exact-empty matrix. */
    mat_t m = mat_alloc(1000000000, 1000000000);

    if (m.data != NULL || m.rows != 0 || m.cols != 0) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_free(&m);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_copy_shape_mismatch(void) {
    mat_t a = mat_alloc(2, 3);
    mat_t b = mat_alloc(3, 2);

    if (a.data == NULL || b.data == NULL) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    if (mat_copy(b, a) == ML_STATUS_OK) {
        mat_free(&a);
        mat_free(&b);
        return ML_STATUS_ERROR;
    }

    mat_free(&a);
    mat_free(&b);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_bias_rowwise_rejects_invalid_args(void) {
    mat_t y = mat_alloc(2, 3);
    mat_t invalid;
    f32 bias[3];

    if (y.data == NULL) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    bias[0] = 1.0f;
    bias[1] = 1.0f;
    bias[2] = 1.0f;

    if (mat_add_bias_rowwise(y, NULL) == ML_STATUS_OK) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    if (mat_add_bias_rowwise(invalid, bias) == ML_STATUS_OK) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_fill(y, 2.0f);
    if (mat_add_bias_rowwise(y, &y.data[1]) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(y.data[0], 2.0f)) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    bias[2] = NAN;
    if (mat_add_bias_rowwise(y, bias) != ML_STATUS_INVALID_STATE ||
        !near_f32(y.data[0], 2.0f)) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    bias[2] = 1.0f;
    y.data[5] = INFINITY;
    if (mat_add_bias_rowwise(y, bias) != ML_STATUS_INVALID_STATE ||
        !near_f32(y.data[0], 2.0f)) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_fill(y, 2.0f);
    bias[2] = FLT_MAX;
    /* FLT_MAX + 2 rounds back to FLT_MAX, even in double precision.
     * Use two large operands to exercise real overflow in the final cell. */
    y.data[5] = FLT_MAX;
    if (mat_add_bias_rowwise(y, bias) != ML_STATUS_INVALID_STATE ||
        !near_f32(y.data[0], 2.0f) || y.data[5] != FLT_MAX) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_rejects_invalid_shape(void) {
    mat_t invalid;

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (mat_softmax_rowwise_inplace(invalid) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_rejects_nonfinite_atomically(void) {
    mat_t y = mat_alloc(2, 3);

    if (y.data == NULL) {
        return ML_STATUS_ERROR;
    }

    y.data[0] = 1.0f;
    y.data[1] = 2.0f;
    y.data[2] = 3.0f;
    y.data[3] = 4.0f;
    y.data[4] = NAN;
    y.data[5] = 6.0f;

    if (mat_softmax_rowwise_inplace(y) != ML_STATUS_ERROR ||
        !near_f32(y.data[0], 1.0f) || !near_f32(y.data[1], 2.0f) || !near_f32(y.data[2], 3.0f)) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    y.data[3] = -INFINITY;
    y.data[4] = -INFINITY;
    y.data[5] = -INFINITY;
    if (mat_softmax_rowwise_inplace(y) != ML_STATUS_ERROR ||
        !near_f32(y.data[0], 1.0f) || !near_f32(y.data[1], 2.0f) || !near_f32(y.data[2], 3.0f)) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    y.data[3] = INFINITY;
    y.data[4] = 0.0f;
    y.data[5] = 0.0f;
    if (mat_softmax_rowwise_inplace(y) != ML_STATUS_ERROR) {
        mat_free(&y);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_copy_supports_overlapping_views(void) {
    f32 storage[4];
    mat_t src;
    mat_t dst;

    storage[0] = 0.0f;
    storage[1] = 1.0f;
    storage[2] = 2.0f;
    storage[3] = 3.0f;
    src.data = &storage[0];
    src.rows = 1;
    src.cols = 3;
    dst.data = &storage[1];
    dst.rows = 1;
    dst.cols = 3;

    if (mat_copy(dst, src) != ML_STATUS_OK ||
        !near_f32(storage[0], 0.0f) || !near_f32(storage[1], 0.0f) ||
        !near_f32(storage[2], 1.0f) || !near_f32(storage[3], 2.0f)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_cross_entropy_rejects_target_count_mismatch(void) {
    mat_t probs = mat_alloc(2, 3);
    uint8_t targets[1];
    f32 loss;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    targets[0] = 0;

    /* probs has 2 rows but only 1 target is supplied. */
    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, &loss) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_cross_entropy_rejects_null_args(void) {
    mat_t probs = mat_alloc(1, 3);
    uint8_t targets[1];
    f32 loss;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    targets[0] = 0;

    if (mat_cross_entropy_loss_from_probs(probs, NULL, 1u, &loss) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, NULL) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_cross_entropy_rejects_zero_probability(void) {
    mat_t probs = mat_alloc(1, 3);
    uint8_t targets[1];
    f32 loss;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    /* Target class has exactly zero probability: log(0) is undefined. */
    probs.data[0] = 0.0f;
    probs.data[1] = 0.5f;
    probs.data[2] = 0.5f;

    targets[0] = 0;

    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, &loss) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_cross_entropy_rejects_invalid_probability(void) {
    mat_t probs = mat_alloc(1, 3);
    uint8_t targets[1];
    f32 loss = 7.0f;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.7f;
    probs.data[1] = NAN;
    probs.data[2] = 0.3f;
    targets[0] = 0;

    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, &loss) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(loss, 7.0f)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[1] = 1.1f;
    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, &loss) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(loss, 7.0f)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.7f;
    probs.data[1] = 0.2f;
    probs.data[2] = 0.2f;
    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, &loss) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(loss, 7.0f)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_cross_entropy_rejects_output_aliases(void) {
    mat_t probs = mat_alloc(1, 3);
    uint8_t targets[1] = { 0 };
    union {
        f32 loss;
        uint8_t target_bytes[sizeof(f32)];
    } shared;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.7f;
    probs.data[1] = 0.2f;
    probs.data[2] = 0.1f;

    if (mat_cross_entropy_loss_from_probs(probs, targets, 1u, &probs.data[0]) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(probs.data[0], 0.7f)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    shared.loss = 0.0f;
    shared.target_bytes[0] = 0;
    if (mat_cross_entropy_loss_from_probs(probs, shared.target_bytes, 1u, &shared.loss) !=
        ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_cross_entropy_backward_rejects_bad_shapes(void) {
    mat_t probs = mat_alloc(1, 3);
    mat_t wrong_grad = mat_alloc(1, 2);
    uint8_t targets[1];
    uint8_t targets_wrong_count[2];

    if (probs.data == NULL || wrong_grad.data == NULL) {
        mat_free(&probs);
        mat_free(&wrong_grad);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.7f;
    probs.data[1] = 0.2f;
    probs.data[2] = 0.1f;

    targets[0] = 0;
    targets_wrong_count[0] = 0;
    targets_wrong_count[1] = 1;

    /* grad_out shape does not match probs shape. */
    if (mat_softmax_cross_entropy_backward(probs, targets, 1u, wrong_grad) == ML_STATUS_OK) {
        mat_free(&probs);
        mat_free(&wrong_grad);
        return ML_STATUS_ERROR;
    }

    mat_free(&wrong_grad);

    /* target_count does not match probs.rows. */
    {
        mat_t grad = mat_alloc(1, 3);

        if (grad.data == NULL) {
            mat_free(&probs);
            mat_free(&grad);
            return ML_STATUS_ERROR;
        }

        if (mat_softmax_cross_entropy_backward(probs, targets_wrong_count, 2u, grad) == ML_STATUS_OK) {
            mat_free(&probs);
            mat_free(&grad);
            return ML_STATUS_ERROR;
        }

        mat_free(&grad);
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_cross_entropy_backward_rejects_invalid_input_atomically(void) {
    mat_t probs = mat_alloc(2, 2);
    mat_t grad = mat_alloc(2, 2);
    uint8_t targets[2];

    if (probs.data == NULL || grad.data == NULL) {
        mat_free(&probs);
        mat_free(&grad);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.75f;
    probs.data[1] = 0.25f;
    probs.data[2] = 0.50f;
    probs.data[3] = 0.50f;
    targets[0] = 0;
    targets[1] = 2;
    mat_fill(grad, 7.0f);

    if (mat_softmax_cross_entropy_backward(probs, targets, 2u, grad) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(grad.data[0], 7.0f)) {
        mat_free(&probs);
        mat_free(&grad);
        return ML_STATUS_ERROR;
    }

    targets[1] = 1;
    probs.data[3] = INFINITY;
    if (mat_softmax_cross_entropy_backward(probs, targets, 2u, grad) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(grad.data[0], 7.0f)) {
        mat_free(&probs);
        mat_free(&grad);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.75f;
    probs.data[1] = 0.20f;
    probs.data[2] = 0.50f;
    probs.data[3] = 0.50f;
    if (mat_softmax_cross_entropy_backward(probs, targets, 2u, grad) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(grad.data[0], 7.0f)) {
        mat_free(&probs);
        mat_free(&grad);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    mat_free(&grad);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_softmax_cross_entropy_backward_rejects_aliases(void) {
    f32 storage[4] = { 0.7f, 0.2f, 0.1f, 9.0f };
    mat_t probs;
    mat_t shifted_grad;
    mat_t owned_grad = mat_alloc(1, 3);
    uint8_t targets[1] = { 0 };

    if (owned_grad.data == NULL) {
        mat_free(&owned_grad);
        return ML_STATUS_ERROR;
    }

    probs.data = storage;
    probs.rows = 1;
    probs.cols = 3;
    shifted_grad.data = &storage[1];
    shifted_grad.rows = 1;
    shifted_grad.cols = 3;

    if (mat_softmax_cross_entropy_backward(probs, targets, 1u, probs) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(storage[0], 0.7f) ||
        mat_softmax_cross_entropy_backward(probs, targets, 1u, shifted_grad) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(storage[1], 0.2f) || !near_f32(storage[3], 9.0f)) {
        mat_free(&owned_grad);
        return ML_STATUS_ERROR;
    }

    mat_fill(owned_grad, 7.0f);
    owned_grad.data[0] = 0.0f;
    if (mat_softmax_cross_entropy_backward(
            probs, (const uint8_t*)owned_grad.data, 1u, owned_grad) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(owned_grad.data[1], 7.0f)) {
        mat_free(&owned_grad);
        return ML_STATUS_ERROR;
    }

    mat_free(&owned_grad);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_relu_backward_rejects_invalid_args(void) {
    mat_t y = mat_alloc(1, 4);
    mat_t dy = mat_alloc(1, 4);
    mat_t wrong_dy = mat_alloc(1, 3);
    mat_t dx = mat_alloc(1, 4);

    if (y.data == NULL || dy.data == NULL || wrong_dy.data == NULL || dx.data == NULL) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    if (mat_relu_backward(dx, y, wrong_dy) != ML_STATUS_INVALID_ARGUMENT ||
        mat_relu_backward(y, y, dy) != ML_STATUS_INVALID_ARGUMENT ||
        mat_relu_backward(dy, y, dy) != ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    mat_fill(y, 1.0f);
    mat_fill(dy, 2.0f);
    mat_fill(dx, 7.0f);
    y.data[3] = NAN;
    if (mat_relu_backward(dx, y, dy) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(dx.data[0], 7.0f)) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    y.data[3] = 1.0f;
    dy.data[3] = INFINITY;
    if (mat_relu_backward(dx, y, dy) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(dx.data[0], 7.0f)) {
        mat_free(&y);
        mat_free(&dy);
        mat_free(&wrong_dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    mat_free(&dy);
    mat_free(&wrong_dy);
    mat_free(&dx);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_bias_grad_rejects_invalid_args(void) {
    mat_t invalid;
    mat_t dy = mat_alloc(2, 3);
    f32 grad[3];

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (dy.data == NULL) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    if (mat_bias_grad_rowwise(invalid, grad) == ML_STATUS_OK) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    if (mat_bias_grad_rowwise(dy, NULL) == ML_STATUS_OK) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    mat_fill(dy, 1.0f);
    if (mat_bias_grad_rowwise(dy, &dy.data[1]) != ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    grad[0] = 7.0f;
    grad[1] = 7.0f;
    grad[2] = 7.0f;
    dy.data[5] = NAN;
    if (mat_bias_grad_rowwise(dy, grad) != ML_STATUS_INVALID_STATE ||
        !near_f32(grad[0], 7.0f) || !near_f32(grad[2], 7.0f)) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    dy.data[0] = 1.0f;
    dy.data[1] = 2.0f;
    dy.data[2] = FLT_MAX;
    dy.data[3] = 3.0f;
    dy.data[4] = 4.0f;
    dy.data[5] = FLT_MAX;
    if (mat_bias_grad_rowwise(dy, grad) != ML_STATUS_INVALID_STATE ||
        !near_f32(grad[0], 7.0f) || !near_f32(grad[1], 7.0f) ||
        !near_f32(grad[2], 7.0f)) {
        mat_free(&dy);
        return ML_STATUS_ERROR;
    }

    mat_free(&dy);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_fill_uniform_random_in_range(void) {
    mat_t m = mat_alloc(4, 4);
    mat_t one;
    ml_rng rng;
    int i;
    int count;

    if (m.data == NULL) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, 12345u)) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    if (mat_fill_uniform_random(m, &rng, -1.0f, 1.0f) != ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    count = m.rows * m.cols;
    for (i = 0; i < count; ++i) {
        if (m.data[i] < -1.0f || m.data[i] >= 1.0f) {
            mat_free(&m);
            return ML_STATUS_ERROR;
        }
    }

    one.data = m.data;
    one.rows = 1;
    one.cols = 1;
    if (!ml_rng_seed(&rng, 1584200935u) ||
        mat_fill_uniform_random(one, &rng, -FLT_MAX, FLT_MAX) != ML_STATUS_OK ||
        one.data[0] < -FLT_MAX || !(one.data[0] < FLT_MAX)) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_free(&m);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_fill_uniform_random_rejects_invalid_args(void) {
    mat_t m = mat_alloc(2, 2);
    mat_t invalid;
    mat_t alias_matrix;
    ml_rng rng;
    union {
        ml_rng rng;
        f32 data[3];
    } alias_storage;
    uint32_t state_before;

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (m.data == NULL) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, 1u)) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    /* NULL rng. */
    if (mat_fill_uniform_random(m, NULL, 0.0f, 1.0f) == ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    /* low >= high. */
    if (mat_fill_uniform_random(m, &rng, 1.0f, 1.0f) == ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    m.data[0] = 7.0f;
    state_before = rng.state;
    if (mat_fill_uniform_random(m, &rng, -INFINITY, 1.0f) != ML_STATUS_INVALID_ARGUMENT ||
        mat_fill_uniform_random(m, &rng, 0.0f, INFINITY) != ML_STATUS_INVALID_ARGUMENT ||
        mat_fill_uniform_random(m, &rng, NAN, 1.0f) != ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || !near_f32(m.data[0], 7.0f)) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    /* invalid shape. */
    if (mat_fill_uniform_random(invalid, &rng, 0.0f, 1.0f) == ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    alias_matrix.data = alias_storage.data;
    alias_matrix.rows = 1;
    alias_matrix.cols = 3;
    ml_rng_reset(&alias_storage.rng);
    if (!ml_rng_seed(&alias_storage.rng, 9u)) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }
    state_before = alias_storage.rng.state;
    if (mat_fill_uniform_random(alias_matrix, &alias_storage.rng, 0.0f, 1.0f) !=
            ML_STATUS_INVALID_ARGUMENT ||
        alias_storage.rng.state != state_before ||
        alias_storage.rng.initial_seed != 9u || alias_storage.rng.is_seeded != 1) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_free(&m);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_axpy_rejects_invalid_args(void) {
    mat_t y = mat_alloc(1, 3);
    mat_t x = mat_alloc(1, 3);
    mat_t wrong_x = mat_alloc(1, 2);
    f32 overlap_storage[4];
    mat_t overlap_y;
    mat_t overlap_x;

    if (y.data == NULL || x.data == NULL || wrong_x.data == NULL) {
        mat_free(&y);
        mat_free(&x);
        mat_free(&wrong_x);
        return ML_STATUS_ERROR;
    }

    if (mat_axpy_inplace(y, 1.0f, wrong_x) != ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&y);
        mat_free(&x);
        mat_free(&wrong_x);
        return ML_STATUS_ERROR;
    }

    overlap_storage[0] = 1.0f;
    overlap_storage[1] = 2.0f;
    overlap_storage[2] = 3.0f;
    overlap_storage[3] = 4.0f;
    overlap_y.data = &overlap_storage[0];
    overlap_y.rows = 1;
    overlap_y.cols = 3;
    overlap_x.data = &overlap_storage[1];
    overlap_x.rows = 1;
    overlap_x.cols = 3;
    if (mat_axpy_inplace(overlap_y, 1.0f, overlap_x) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(overlap_storage[0], 1.0f) ||
        mat_axpy_inplace(overlap_y, NAN, overlap_y) != ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&y);
        mat_free(&x);
        mat_free(&wrong_x);
        return ML_STATUS_ERROR;
    }

    mat_fill(y, 7.0f);
    mat_fill(x, 1.0f);
    x.data[2] = INFINITY;
    if (mat_axpy_inplace(y, 1.0f, x) != ML_STATUS_INVALID_STATE ||
        !near_f32(y.data[0], 7.0f)) {
        mat_free(&y);
        mat_free(&x);
        mat_free(&wrong_x);
        return ML_STATUS_ERROR;
    }

    mat_free(&y);
    mat_free(&x);
    mat_free(&wrong_x);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_embedding_lookup_known_answer(void) {
    mat_t table = mat_alloc(4, 2);
    mat_t out = mat_alloc(3, 2);
    uint8_t indices[3];

    if (table.data == NULL || out.data == NULL) {
        mat_free(&table);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    /*
     * table = [[0, 1],   (row 0)
     *          [2, 3],   (row 1)
     *          [4, 5],   (row 2)
     *          [6, 7]]   (row 3)
     */
    table.data[0] = 0.0f;
    table.data[1] = 1.0f;
    table.data[2] = 2.0f;
    table.data[3] = 3.0f;
    table.data[4] = 4.0f;
    table.data[5] = 5.0f;
    table.data[6] = 6.0f;
    table.data[7] = 7.0f;

    /* Lookup rows 2, 0, 2 again (repeated index is intentional). */
    indices[0] = 2;
    indices[1] = 0;
    indices[2] = 2;

    if (mat_embedding_lookup(out, table, indices, 3u) != ML_STATUS_OK) {
        mat_free(&table);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(out.data[0], 4.0f) || !near_f32(out.data[1], 5.0f) ||
        !near_f32(out.data[2], 0.0f) || !near_f32(out.data[3], 1.0f) ||
        !near_f32(out.data[4], 4.0f) || !near_f32(out.data[5], 5.0f)) {
        mat_free(&table);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    mat_free(&table);
    mat_free(&out);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_embedding_lookup_rejects_bad_args(void) {
    mat_t table = mat_alloc(4, 2);
    mat_t out = mat_alloc(3, 2);
    mat_t wrong_out = mat_alloc(2, 2);
    uint8_t indices[3];
    uint8_t bad_indices[3];
    uint8_t alias_indices[4];
    union {
        f32 aligned[7];
        uint8_t bytes[7 * sizeof(f32)];
    } index_output_alias;
    mat_t alias_out;
    uint8_t* overlapping_indices;

    if (table.data == NULL || out.data == NULL || wrong_out.data == NULL) {
        mat_free(&table);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    indices[0] = 0;
    indices[1] = 1;
    indices[2] = 2;

    bad_indices[0] = 0;
    bad_indices[1] = 4; /* table only has rows 0..3 */
    bad_indices[2] = 2;
    alias_indices[0] = 3;
    alias_indices[1] = 2;
    alias_indices[2] = 1;
    alias_indices[3] = 0;

    /* out.rows does not match index_count. */
    if (mat_embedding_lookup(wrong_out, table, indices, 3u) == ML_STATUS_OK) {
        mat_free(&table);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* out-of-range index. */
    mat_fill(out, 7.0f);
    if (mat_embedding_lookup(out, table, bad_indices, 3u) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(out.data[0], 7.0f)) {
        mat_free(&table);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    if (mat_embedding_lookup(table, table, alias_indices, 4u) != ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&table);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    alias_out.data = &index_output_alias.aligned[1];
    alias_out.rows = 3;
    alias_out.cols = 2;
    overlapping_indices = &index_output_alias.bytes[5];
    overlapping_indices[0] = 0;
    overlapping_indices[1] = 1;
    overlapping_indices[2] = 2;
    if (mat_embedding_lookup(alias_out, table, overlapping_indices, 3u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        overlapping_indices[0] != 0 || overlapping_indices[1] != 1 ||
        overlapping_indices[2] != 2) {
        mat_free(&table);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    table.data[7] = NAN;
    mat_fill(out, 7.0f);
    if (mat_embedding_lookup(out, table, indices, 3u) != ML_STATUS_INVALID_STATE ||
        !near_f32(out.data[0], 7.0f)) {
        mat_free(&table);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* NULL indices. */
    if (mat_embedding_lookup(out, table, NULL, 3u) == ML_STATUS_OK) {
        mat_free(&table);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    mat_free(&table);
    mat_free(&out);
    mat_free(&wrong_out);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_embedding_backward_accumulates_repeated_index(void) {
    mat_t d_table = mat_alloc(3, 2);
    mat_t d_out = mat_alloc(3, 2);
    uint8_t indices[3];

    if (d_table.data == NULL || d_out.data == NULL) {
        mat_free(&d_table);
        mat_free(&d_out);
        return ML_STATUS_ERROR;
    }

    /* d_table starts zeroed by mat_alloc (calloc). */

    /*
     * d_out = [[1, 2],
     *          [3, 4],
     *          [5, 6]]
     */
    d_out.data[0] = 1.0f;
    d_out.data[1] = 2.0f;
    d_out.data[2] = 3.0f;
    d_out.data[3] = 4.0f;
    d_out.data[4] = 5.0f;
    d_out.data[5] = 6.0f;

    /* Row 1 is targeted twice: gradients from rows 0 and 2 of d_out
     * must both accumulate into d_table row 1, not overwrite each other. */
    indices[0] = 1;
    indices[1] = 0;
    indices[2] = 1;

    if (mat_embedding_backward(d_table, indices, 3u, d_out) != ML_STATUS_OK) {
        mat_free(&d_table);
        mat_free(&d_out);
        return ML_STATUS_ERROR;
    }

    /*
     * indices = [1, 0, 1], so:
     * row 0 (targeted once, by d_out[1])     = [3, 4]
     * row 1 (d_out[0] + d_out[2])            = [1+5, 2+6] = [6, 8]
     * row 2 (never targeted -- index 2 never appears in indices) = [0, 0]
     */
    if (!near_f32(d_table.data[0], 3.0f) || !near_f32(d_table.data[1], 4.0f) ||
        !near_f32(d_table.data[2], 6.0f) || !near_f32(d_table.data[3], 8.0f) ||
        !near_f32(d_table.data[4], 0.0f) || !near_f32(d_table.data[5], 0.0f)) {
        mat_free(&d_table);
        mat_free(&d_out);
        return ML_STATUS_ERROR;
    }

    mat_free(&d_table);
    mat_free(&d_out);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_embedding_backward_rejects_bad_args(void) {
    mat_t d_table = mat_alloc(3, 2);
    mat_t d_out = mat_alloc(3, 2);
    mat_t wrong_d_out = mat_alloc(2, 2);
    uint8_t indices[3];
    uint8_t bad_indices[3];
    union {
        f32 aligned[7];
        uint8_t bytes[7 * sizeof(f32)];
    } index_table_alias;
    mat_t alias_table;
    uint8_t* overlapping_indices;

    if (d_table.data == NULL || d_out.data == NULL || wrong_d_out.data == NULL) {
        mat_free(&d_table);
        mat_free(&d_out);
        mat_free(&wrong_d_out);
        return ML_STATUS_ERROR;
    }

    indices[0] = 0;
    indices[1] = 1;
    indices[2] = 2;

    bad_indices[0] = 0;
    bad_indices[1] = 3; /* d_table only has rows 0..2 */
    bad_indices[2] = 1;

    /* d_out.rows does not match index_count. */
    if (mat_embedding_backward(d_table, indices, 3u, wrong_d_out) == ML_STATUS_OK) {
        mat_free(&d_table);
        mat_free(&d_out);
        mat_free(&wrong_d_out);
        return ML_STATUS_ERROR;
    }

    /* A later out-of-range index must be rejected before any accumulation. */
    mat_fill(d_table, 7.0f);
    if (mat_embedding_backward(d_table, bad_indices, 3u, d_out) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(d_table.data[0], 7.0f)) {
        mat_free(&d_table);
        mat_free(&d_out);
        mat_free(&wrong_d_out);
        return ML_STATUS_ERROR;
    }

    if (mat_embedding_backward(d_table, indices, 3u, d_table) != ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&d_table);
        mat_free(&d_out);
        mat_free(&wrong_d_out);
        return ML_STATUS_ERROR;
    }

    alias_table.data = &index_table_alias.aligned[1];
    alias_table.rows = 3;
    alias_table.cols = 2;
    overlapping_indices = &index_table_alias.bytes[5];
    overlapping_indices[0] = 0;
    overlapping_indices[1] = 1;
    overlapping_indices[2] = 2;
    if (mat_embedding_backward(alias_table, overlapping_indices, 3u, d_out) !=
            ML_STATUS_INVALID_ARGUMENT ||
        overlapping_indices[0] != 0 || overlapping_indices[1] != 1 ||
        overlapping_indices[2] != 2) {
        mat_free(&d_table);
        mat_free(&d_out);
        mat_free(&wrong_d_out);
        return ML_STATUS_ERROR;
    }

    d_out.data[5] = INFINITY;
    if (mat_embedding_backward(d_table, indices, 3u, d_out) != ML_STATUS_INVALID_STATE ||
        !near_f32(d_table.data[0], 7.0f)) {
        mat_free(&d_table);
        mat_free(&d_out);
        mat_free(&wrong_d_out);
        return ML_STATUS_ERROR;
    }

    indices[0] = 0;
    indices[1] = 1;
    indices[2] = 1;
    d_out.data[0] = 1.0f;
    d_out.data[1] = 1.0f;
    d_out.data[2] = 2.0f;
    d_out.data[3] = FLT_MAX;
    d_out.data[4] = 3.0f;
    d_out.data[5] = FLT_MAX;
    if (mat_embedding_backward(d_table, indices, 3u, d_out) != ML_STATUS_INVALID_STATE ||
        !near_f32(d_table.data[0], 7.0f) || !near_f32(d_table.data[1], 7.0f) ||
        !near_f32(d_table.data[2], 7.0f) || !near_f32(d_table.data[3], 7.0f)) {
        mat_free(&d_table);
        mat_free(&d_out);
        mat_free(&wrong_d_out);
        return ML_STATUS_ERROR;
    }

    /* NULL indices. */
    if (mat_embedding_backward(d_table, NULL, 3u, d_out) == ML_STATUS_OK) {
        mat_free(&d_table);
        mat_free(&d_out);
        mat_free(&wrong_d_out);
        return ML_STATUS_ERROR;
    }

    mat_free(&d_table);
    mat_free(&d_out);
    mat_free(&wrong_d_out);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_embedding_lookup_then_backward_round_trip(void) {
    mat_t table = mat_alloc(4, 2);
    mat_t looked_up = mat_alloc(3, 2);
    mat_t d_out = mat_alloc(3, 2);
    mat_t d_table = mat_alloc(4, 2);
    uint8_t indices[3];

    if (table.data == NULL || looked_up.data == NULL ||
        d_out.data == NULL || d_table.data == NULL) {
        mat_free(&table);
        mat_free(&looked_up);
        mat_free(&d_out);
        mat_free(&d_table);
        return ML_STATUS_ERROR;
    }

    /*
     * table = [[10, 11],
     *          [12, 13],
     *          [14, 15],
     *          [16, 17]]
     */
    table.data[0] = 10.0f; table.data[1] = 11.0f;
    table.data[2] = 12.0f; table.data[3] = 13.0f;
    table.data[4] = 14.0f; table.data[5] = 15.0f;
    table.data[6] = 16.0f; table.data[7] = 17.0f;

    /* Same indices array drives both the forward lookup and the backward
     * scatter-add, exactly as a real training step would use it. */
    indices[0] = 2;
    indices[1] = 0;
    indices[2] = 2;

    if (mat_embedding_lookup(looked_up, table, indices, 3u) != ML_STATUS_OK) {
        mat_free(&table);
        mat_free(&looked_up);
        mat_free(&d_out);
        mat_free(&d_table);
        return ML_STATUS_ERROR;
    }

    /* Forward output must reflect the rows actually addressed by indices:
     * rows 2, 0, 2 of the table. */
    if (!near_f32(looked_up.data[0], 14.0f) || !near_f32(looked_up.data[1], 15.0f) ||
        !near_f32(looked_up.data[2], 10.0f) || !near_f32(looked_up.data[3], 11.0f) ||
        !near_f32(looked_up.data[4], 14.0f) || !near_f32(looked_up.data[5], 15.0f)) {
        mat_free(&table);
        mat_free(&looked_up);
        mat_free(&d_out);
        mat_free(&d_table);
        return ML_STATUS_ERROR;
    }

    /* A downstream gradient, one row per lookup position. */
    d_out.data[0] = 1.0f; d_out.data[1] = 1.0f;
    d_out.data[2] = 2.0f; d_out.data[3] = 2.0f;
    d_out.data[4] = 3.0f; d_out.data[5] = 3.0f;

    /* d_table must be zeroed by the caller first -- mat_alloc already
     * zeros it via calloc, so no explicit mat_zero call is needed here,
     * but the requirement itself is exercised by relying on it. */
    if (mat_embedding_backward(d_table, indices, 3u, d_out) != ML_STATUS_OK) {
        mat_free(&table);
        mat_free(&looked_up);
        mat_free(&d_out);
        mat_free(&d_table);
        return ML_STATUS_ERROR;
    }

    /*
     * The gradient must land in exactly the rows the forward pass read
     * from, using the same indices array:
     * row 0 (read once, by position 1) = d_out[1] = [2, 2]
     * row 1 (never read)               = [0, 0]
     * row 2 (read twice, positions 0,2)= d_out[0] + d_out[2] = [1+3, 1+3] = [4, 4]
     * row 3 (never read)               = [0, 0]
     */
    if (!near_f32(d_table.data[0], 2.0f) || !near_f32(d_table.data[1], 2.0f) ||
        !near_f32(d_table.data[2], 0.0f) || !near_f32(d_table.data[3], 0.0f) ||
        !near_f32(d_table.data[4], 4.0f) || !near_f32(d_table.data[5], 4.0f) ||
        !near_f32(d_table.data[6], 0.0f) || !near_f32(d_table.data[7], 0.0f)) {
        mat_free(&table);
        mat_free(&looked_up);
        mat_free(&d_out);
        mat_free(&d_table);
        return ML_STATUS_ERROR;
    }

    mat_free(&table);
    mat_free(&looked_up);
    mat_free(&d_out);
    mat_free(&d_table);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_scale_inplace_known_answer(void) {
    mat_t m = mat_alloc(1, 3);

    if (m.data == NULL) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    m.data[0] = 2.0f;
    m.data[1] = -3.0f;
    m.data[2] = 0.5f;

    if (mat_scale_inplace(m, 4.0f) != ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(m.data[0], 8.0f) || !near_f32(m.data[1], -12.0f) || !near_f32(m.data[2], 2.0f)) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_free(&m);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_scale_inplace_rejects_invalid_args(void) {
    mat_t invalid;
    mat_t m = mat_alloc(1, 3);

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (m.data == NULL) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_fill(m, 7.0f);
    if (mat_scale_inplace(invalid, 2.0f) == ML_STATUS_OK ||
        mat_scale_inplace(m, INFINITY) != ML_STATUS_INVALID_ARGUMENT ||
        !near_f32(m.data[0], 7.0f)) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    m.data[2] = NAN;
    if (mat_scale_inplace(m, 2.0f) != ML_STATUS_INVALID_STATE ||
        !near_f32(m.data[0], 7.0f)) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_free(&m);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_topk_mask_known_answer(void) {
    mat_t m = mat_alloc(1, 5);

    if (m.data == NULL) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    /* Values: [3, 1, 4, 1, 5]. Top-2 are 5 and 4; everything else masked. */
    m.data[0] = 3.0f;
    m.data[1] = 1.0f;
    m.data[2] = 4.0f;
    m.data[3] = 1.0f;
    m.data[4] = 5.0f;

    if (mat_topk_mask_inplace(m, 2) != ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    if (!isinf(m.data[0]) || m.data[0] > 0.0f) { /* 3 -> masked */
        mat_free(&m);
        return ML_STATUS_ERROR;
    }
    if (!isinf(m.data[1]) || m.data[1] > 0.0f) { /* 1 -> masked */
        mat_free(&m);
        return ML_STATUS_ERROR;
    }
    if (!near_f32(m.data[2], 4.0f)) { /* 4 -> survives */
        mat_free(&m);
        return ML_STATUS_ERROR;
    }
    if (!isinf(m.data[3]) || m.data[3] > 0.0f) { /* 1 -> masked */
        mat_free(&m);
        return ML_STATUS_ERROR;
    }
    if (!near_f32(m.data[4], 5.0f)) { /* 5 -> survives */
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_free(&m);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_topk_mask_no_restriction(void) {
    mat_t m = mat_alloc(1, 4);
    f32 original[4];
    int i;

    if (m.data == NULL) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    m.data[0] = 3.0f;
    m.data[1] = 1.0f;
    m.data[2] = 4.0f;
    m.data[3] = 1.5f;

    for (i = 0; i < 4; ++i) {
        original[i] = m.data[i];
    }

    /* k <= 0 is "no restriction": values must be untouched. */
    if (mat_topk_mask_inplace(m, 0) != ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < 4; ++i) {
        if (!near_f32(m.data[i], original[i])) {
            mat_free(&m);
            return ML_STATUS_ERROR;
        }
    }

    /* k >= cols is also "no restriction". */
    if (mat_topk_mask_inplace(m, 4) != ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < 4; ++i) {
        if (!near_f32(m.data[i], original[i])) {
            mat_free(&m);
            return ML_STATUS_ERROR;
        }
    }

    mat_free(&m);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_topk_mask_composes_with_softmax(void) {
    mat_t m = mat_alloc(1, 6);
    int i;
    int nonzero_count;

    if (m.data == NULL) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    m.data[0] = 1.0f;
    m.data[1] = 5.0f;
    m.data[2] = 2.0f;
    m.data[3] = 9.0f;
    m.data[4] = 0.5f;
    m.data[5] = 7.0f;

    if (mat_topk_mask_inplace(m, 3) != ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    if (mat_softmax_rowwise_inplace(m) != ML_STATUS_OK) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    /* Exactly 3 entries should have nonzero probability, and the row
     * must still sum to 1 -- proving the -INFINITY masking composes
     * correctly with softmax's normalization instead of leaving the
     * remaining probabilities under-summed. */
    nonzero_count = 0;
    {
        double sum = 0.0;

        for (i = 0; i < 6; ++i) {
            if (m.data[i] > 0.0f) {
                nonzero_count++;
            }
            sum += (double)m.data[i];
        }

        if (fabs(sum - 1.0) > 1e-4) {
            mat_free(&m);
            return ML_STATUS_ERROR;
        }
    }

    if (nonzero_count != 3) {
        mat_free(&m);
        return ML_STATUS_ERROR;
    }

    mat_free(&m);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_topk_mask_rejects_invalid_shape(void) {
    mat_t invalid;

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (mat_topk_mask_inplace(invalid, 2) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_sample_multinomial_all_mass_one_class(void) {
    mat_t probs = mat_alloc(1, 4);
    ml_rng rng;
    int trial;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.0f;
    probs.data[1] = 0.0f;
    probs.data[2] = 1.0f;
    probs.data[3] = 0.0f;

    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, 1u)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    /* Regardless of the random draw, all mass on class 2 must always
     * yield class 2. */
    for (trial = 0; trial < 50; ++trial) {
        int index = -1;

        if (mat_sample_row_multinomial(probs, 0, &rng, &index) != ML_STATUS_OK) {
            mat_free(&probs);
            return ML_STATUS_ERROR;
        }

        if (index != 2) {
            mat_free(&probs);
            return ML_STATUS_ERROR;
        }
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_sample_multinomial_deterministic_given_seed(void) {
    mat_t probs = mat_alloc(1, 3);
    ml_rng rng_a;
    ml_rng rng_b;
    int i;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.2f;
    probs.data[1] = 0.3f;
    probs.data[2] = 0.5f;

    ml_rng_reset(&rng_a);
    ml_rng_reset(&rng_b);

    if (!ml_rng_seed(&rng_a, 77u) || !ml_rng_seed(&rng_b, 77u)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < 20; ++i) {
        int index_a = -1;
        int index_b = -1;

        if (mat_sample_row_multinomial(probs, 0, &rng_a, &index_a) != ML_STATUS_OK ||
            mat_sample_row_multinomial(probs, 0, &rng_b, &index_b) != ML_STATUS_OK) {
            mat_free(&probs);
            return ML_STATUS_ERROR;
        }

        if (index_a != index_b) {
            mat_free(&probs);
            return ML_STATUS_ERROR;
        }
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_sample_multinomial_matches_distribution(void) {
    mat_t probs = mat_alloc(1, 3);
    ml_rng rng;
    int counts[3];
    int i;
    const int n = 20000;
    double freq;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.1f;
    probs.data[1] = 0.2f;
    probs.data[2] = 0.7f;

    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, 999u)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    counts[0] = 0;
    counts[1] = 0;
    counts[2] = 0;

    for (i = 0; i < n; ++i) {
        int index = -1;

        if (mat_sample_row_multinomial(probs, 0, &rng, &index) != ML_STATUS_OK || index < 0 || index > 2) {
            mat_free(&probs);
            return ML_STATUS_ERROR;
        }

        counts[index]++;
    }

    /* Empirical frequency must land within a generous but meaningful
     * tolerance of the true probability (binomial std dev at n=20000 is
     * well under 0.01 for these probabilities, so 0.03 is a safe,
     * non-flaky margin that still catches a genuinely broken sampler). */
    freq = (double)counts[0] / (double)n;
    if (fabs(freq - 0.1) > 0.03) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    freq = (double)counts[1] / (double)n;
    if (fabs(freq - 0.2) > 0.03) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    freq = (double)counts[2] / (double)n;
    if (fabs(freq - 0.7) > 0.03) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_sample_multinomial_rejects_bad_args(void) {
    mat_t probs = mat_alloc(1, 3);
    mat_t invalid;
    mat_t alias_probs;
    ml_rng rng;
    union {
        ml_rng rng;
        f32 probs[3];
    } rng_prob_alias;
    union {
        int output;
        f32 probs[3];
    } output_prob_alias;
    union {
        ml_rng rng;
        int output;
    } rng_output_alias;
    int index;
    uint64_t state_before;

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.3f;
    probs.data[1] = 0.3f;
    probs.data[2] = 0.4f;

    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, 1u)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    if (mat_sample_row_multinomial(invalid, 0, &rng, &index) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    if (mat_sample_row_multinomial(probs, -1, &rng, &index) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    if (mat_sample_row_multinomial(probs, 1, &rng, &index) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    if (mat_sample_row_multinomial(probs, 0, NULL, &index) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    if (mat_sample_row_multinomial(probs, 0, &rng, NULL) == ML_STATUS_OK) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    alias_probs.data = rng_prob_alias.probs;
    alias_probs.rows = 1;
    alias_probs.cols = 3;
    ml_rng_reset(&rng_prob_alias.rng);
    if (!ml_rng_seed(&rng_prob_alias.rng, 2u) ||
        mat_sample_row_multinomial(alias_probs, 0, &rng_prob_alias.rng, &index) !=
            ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    alias_probs.data = output_prob_alias.probs;
    if (mat_sample_row_multinomial(alias_probs, 0, &rng, &output_prob_alias.output) !=
        ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    ml_rng_reset(&rng_output_alias.rng);
    if (!ml_rng_seed(&rng_output_alias.rng, 3u) ||
        mat_sample_row_multinomial(probs, 0, &rng_output_alias.rng,
                                  &rng_output_alias.output) !=
            ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    index = 7;
    state_before = rng.state;
    probs.data[0] = 0.3f;
    probs.data[1] = NAN;
    probs.data[2] = 0.7f;
    if (mat_sample_row_multinomial(probs, 0, &rng, &index) != ML_STATUS_INVALID_STATE ||
        rng.state != state_before || index != 7) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.2f;
    probs.data[1] = 0.2f;
    probs.data[2] = 0.2f;
    if (mat_sample_row_multinomial(probs, 0, &rng, &index) != ML_STATUS_INVALID_STATE ||
        rng.state != state_before || index != 7) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.0f;
    probs.data[1] = 0.0f;
    probs.data[2] = 0.0f;
    if (mat_sample_row_multinomial(probs, 0, &rng, &index) != ML_STATUS_INVALID_STATE ||
        rng.state != state_before || index != 7) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_sample_multinomial_rounding_fallback_skips_zero_tail(void) {
    mat_t probs = mat_alloc(1, 3);
    ml_rng rng;
    int index = -1;

    if (probs.data == NULL) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    probs.data[0] = 0.0f;
    probs.data[1] = 0.99995f;
    probs.data[2] = 0.0f;
    ml_rng_reset(&rng);
    /* Seed 15886 produces first u ~= 0.9999733, above the rounded row sum. */
    if (!ml_rng_seed(&rng, 15886u)) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    if (mat_sample_row_multinomial(probs, 0, &rng, &index) != ML_STATUS_OK ||
        index != 1) {
        mat_free(&probs);
        return ML_STATUS_ERROR;
    }

    mat_free(&probs);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_stats_f32_edge_cases(void) {
    const f32 dummy[3] = { 1.0f, 2.0f, 3.0f };
    stats_t s;

    /* NULL pointer: min/max/mean all 0.0. */
    s = stats_f32(NULL, 5u);
    if (!near_f32((f32)s.min, 0.0f) || !near_f32((f32)s.max, 0.0f) || !near_f32((f32)s.mean, 0.0f)) {
        return ML_STATUS_ERROR;
    }

    /* n == 0 with a valid, non-NULL pointer: same all-zero result. */
    s = stats_f32(dummy, 0u);
    if (!near_f32((f32)s.min, 0.0f) || !near_f32((f32)s.max, 0.0f) || !near_f32((f32)s.mean, 0.0f)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_all_finite_f32_edge_cases(void) {
    const f32 dummy[3] = { 1.0f, 2.0f, 3.0f };

    /* NULL pointer: not considered "all finite" (returns 0, not vacuously
     * true) -- confirmed against the real implementation, not assumed. */
    if (all_finite_f32(NULL, 5u) != 0) {
        return ML_STATUS_ERROR;
    }

    /* n == 0 with a valid, non-NULL pointer: same convention, returns 0. */
    if (all_finite_f32(dummy, 0u) != 0) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_layernorm_known_answer(void) {
    mat_t x = mat_alloc(1, 4);
    mat_t out = mat_alloc(1, 4);
    f32 gamma[4];
    f32 beta[4];
    int i;

    if (x.data == NULL || out.data == NULL) {
        mat_free(&x);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    /*
     * x = [1, 2, 3, 4], mean = 2.5, population var = 1.25.
     * epsilon is tiny (1e-8) so it doesn't meaningfully perturb the
     * hand-computed expected values below.
     * rstd = 1/sqrt(1.25) = 0.8944271909999159
     * normalized = [-1.3416407865, -0.4472135955, 0.4472135955, 1.3416407865]
     * gamma=2, beta=1 => out = normalized*2 + 1
     */
    x.data[0] = 1.0f;
    x.data[1] = 2.0f;
    x.data[2] = 3.0f;
    x.data[3] = 4.0f;

    for (i = 0; i < 4; ++i) {
        gamma[i] = 2.0f;
        beta[i] = 1.0f;
    }

    if (mat_layernorm_rowwise(out, x, gamma, beta, 1e-8f) != ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(out.data[0], -1.6832815730f) ||
        !near_f32(out.data[1], 0.1055728090f) ||
        !near_f32(out.data[2], 1.8944271910f) ||
        !near_f32(out.data[3], 3.6832815730f)) {
        mat_free(&x);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    mat_free(&x);
    mat_free(&out);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_layernorm_constant_row(void) {
    mat_t x = mat_alloc(1, 3);
    mat_t out = mat_alloc(1, 3);
    f32 gamma[3];
    f32 beta[3];
    int i;

    if (x.data == NULL || out.data == NULL) {
        mat_free(&x);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    /* A constant row has zero variance -- must not divide by zero (NaN)
     * or produce a non-finite result; epsilon exists precisely for this. */
    x.data[0] = 5.0f;
    x.data[1] = 5.0f;
    x.data[2] = 5.0f;

    for (i = 0; i < 3; ++i) {
        gamma[i] = 1.0f;
        beta[i] = 0.0f;
    }

    if (mat_layernorm_rowwise(out, x, gamma, beta, 1e-8f) != ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    if (!all_finite_f32(out.data, 3u)) {
        mat_free(&x);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    /* Every element normalizes to exactly zero when the row is constant. */
    if (!near_f32(out.data[0], 0.0f) || !near_f32(out.data[1], 0.0f) || !near_f32(out.data[2], 0.0f)) {
        mat_free(&x);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    mat_free(&x);
    mat_free(&out);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_layernorm_rejects_invalid_args(void) {
    mat_t x = mat_alloc(2, 3);
    mat_t out = mat_alloc(2, 3);
    mat_t wrong_out = mat_alloc(2, 2);
    mat_t invalid;
    f32 gamma[3];
    f32 beta[3];
    int i;

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (x.data == NULL || out.data == NULL || wrong_out.data == NULL) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < 3; ++i) {
        gamma[i] = 1.0f;
        beta[i] = 0.0f;
    }

    /* out shape does not match x shape. */
    if (mat_layernorm_rowwise(wrong_out, x, gamma, beta, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* invalid input shape. */
    if (mat_layernorm_rowwise(out, invalid, gamma, beta, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* NULL gamma. */
    if (mat_layernorm_rowwise(out, x, NULL, beta, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* NULL beta. */
    if (mat_layernorm_rowwise(out, x, gamma, NULL, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* epsilon <= 0. */
    if (mat_layernorm_rowwise(out, x, gamma, beta, 0.0f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    if (mat_layernorm_rowwise(out, x, gamma, beta, -1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* The forward contract is out-of-place because backward needs x. */
    if (mat_layernorm_rowwise(x, x, gamma, beta, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* Shifted feature views must not overlap the destination either. */
    if (mat_layernorm_rowwise(out, x, &out.data[1], beta, 1e-5f) !=
            ML_STATUS_INVALID_ARGUMENT ||
        mat_layernorm_rowwise(out, x, gamma, &out.data[1], 1e-5f) !=
            ML_STATUS_INVALID_ARGUMENT) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    /* Non-finite epsilon must not silently collapse normalization. */
    if (mat_layernorm_rowwise(out, x, gamma, beta, INFINITY) == ML_STATUS_OK ||
        mat_layernorm_rowwise(out, x, gamma, beta, NAN) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    out.data[0] = 9.0f;
    x.data[0] = NAN;
    if (mat_layernorm_rowwise(out, x, gamma, beta, 1e-5f) != ML_STATUS_INVALID_STATE ||
        !near_f32(out.data[0], 9.0f)) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }
    x.data[0] = 0.0f;
    gamma[0] = INFINITY;
    if (mat_layernorm_rowwise(out, x, gamma, beta, 1e-5f) != ML_STATUS_INVALID_STATE ||
        !near_f32(out.data[0], 9.0f)) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }
    gamma[0] = 1.0f;
    beta[0] = NAN;
    if (mat_layernorm_rowwise(out, x, gamma, beta, 1e-5f) != ML_STATUS_INVALID_STATE ||
        !near_f32(out.data[0], 9.0f)) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }
    beta[0] = 0.0f;

    x.data[0] = -1.0f;
    x.data[1] = 0.0f;
    x.data[2] = 1.0f;
    x.data[3] = 0.0f;
    x.data[4] = 0.0f;
    x.data[5] = 0.0f;
    gamma[0] = 1.0f;
    gamma[1] = 1.0f;
    gamma[2] = FLT_MAX;
    mat_fill(out, 9.0f);
    if (mat_layernorm_rowwise(out, x, gamma, beta, 1e-5f) != ML_STATUS_INVALID_STATE ||
        !near_f32(out.data[0], 9.0f) || !near_f32(out.data[5], 9.0f)) {
        mat_free(&x);
        mat_free(&out);
        mat_free(&wrong_out);
        return ML_STATUS_ERROR;
    }

    mat_free(&x);
    mat_free(&out);
    mat_free(&wrong_out);
    return ML_STATUS_OK;
}

/*
 * Scalar loss L = sum(out .* dy_fixed), out = layernorm(x, gamma, beta).
 * Standard trick for gradient-checking a backward function that takes an
 * arbitrary upstream gradient dy: treating dy as fixed makes L a genuine
 * scalar function of x/gamma/beta whose finite-difference gradient can be
 * compared directly against mat_layernorm_rowwise_backward's output when
 * that same dy is supplied as the upstream gradient.
 */
static ml_status layernorm_test_scalar_loss(mat_t x, const f32* gamma, const f32* beta,
                                            mat_t dy, f32 epsilon, f32* out_loss) {
    mat_t out = mat_alloc(x.rows, x.cols);
    size_t i;
    size_t count;
    double sum;

    if (out.data == NULL) {
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    if (mat_layernorm_rowwise(out, x, gamma, beta, epsilon) != ML_STATUS_OK) {
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    count = (size_t)x.rows * (size_t)x.cols;
    sum = 0.0;
    for (i = 0; i < count; ++i) {
        sum += (double)out.data[i] * (double)dy.data[i];
    }

    *out_loss = (f32)sum;
    mat_free(&out);
    return ML_STATUS_OK;
}

static ml_status layernorm_numeric_grad_check(mat_t x, const f32* gamma, const f32* beta, mat_t dy, f32 epsilon,
                                              f32* param_ptr, f32 analytic_grad, f32 eps, f32 tol) {
    const f32 original = *param_ptr;
    f32 loss_plus;
    f32 loss_minus;
    f32 numeric_grad;

    *param_ptr = original + eps;
    if (layernorm_test_scalar_loss(x, gamma, beta, dy, epsilon, &loss_plus) != ML_STATUS_OK) {
        *param_ptr = original;
        return ML_STATUS_ERROR;
    }

    *param_ptr = original - eps;
    if (layernorm_test_scalar_loss(x, gamma, beta, dy, epsilon, &loss_minus) != ML_STATUS_OK) {
        *param_ptr = original;
        return ML_STATUS_ERROR;
    }

    *param_ptr = original;

    numeric_grad = (loss_plus - loss_minus) / (2.0f * eps);

    if (fabs((double)numeric_grad - (double)analytic_grad) > (double)tol) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_layernorm_backward_numerical_gradient_check(void) {
    mat_t x = mat_alloc(3, 4);
    mat_t dy = mat_alloc(3, 4);
    mat_t dx = mat_alloc(3, 4);
    f32 gamma[4];
    f32 beta[4];
    f32 dgamma[4];
    f32 dbeta[4];
    const f32 epsilon = 1e-5f;
    const f32 eps = 1e-3f;
    const f32 tol = 5e-2f;
    int i;

    if (x.data == NULL || dy.data == NULL || dx.data == NULL) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    /* Arbitrary, deliberately non-symmetric values -- avoids accidentally
     * hiding a bug behind a degenerate (e.g. all-zero) input. */
    x.data[0] = 0.5f;  x.data[1] = -1.2f; x.data[2] = 2.0f;  x.data[3] = 0.1f;
    x.data[4] = -0.3f; x.data[5] = 1.7f;  x.data[6] = -2.5f; x.data[7] = 0.8f;
    x.data[8] = 3.0f;  x.data[9] = -0.6f; x.data[10] = 0.2f; x.data[11] = -1.1f;

    dy.data[0] = 0.3f;  dy.data[1] = -0.7f; dy.data[2] = 1.1f;  dy.data[3] = -0.2f;
    dy.data[4] = 0.9f;  dy.data[5] = -1.4f; dy.data[6] = 0.4f;  dy.data[7] = 0.6f;
    dy.data[8] = -0.8f; dy.data[9] = 0.2f;  dy.data[10] = -0.5f; dy.data[11] = 1.0f;

    gamma[0] = 1.5f; gamma[1] = 0.7f; gamma[2] = -1.2f; gamma[3] = 2.0f;
    beta[0] = 0.2f;  beta[1] = -0.4f; beta[2] = 0.1f;   beta[3] = -0.9f;

    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, epsilon) != ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        return ML_STATUS_ERROR;
    }

    /* Every entry of dx (small tensor, cheap to check exhaustively). */
    for (i = 0; i < x.rows * x.cols; ++i) {
        if (layernorm_numeric_grad_check(x, gamma, beta, dy, epsilon, &x.data[i], dx.data[i], eps, tol)
            != ML_STATUS_OK) {
            mat_free(&x);
            mat_free(&dy);
            mat_free(&dx);
            return ML_STATUS_ERROR;
        }
    }

    for (i = 0; i < x.cols; ++i) {
        if (layernorm_numeric_grad_check(x, gamma, beta, dy, epsilon, &gamma[i], dgamma[i], eps, tol)
            != ML_STATUS_OK) {
            mat_free(&x);
            mat_free(&dy);
            mat_free(&dx);
            return ML_STATUS_ERROR;
        }
    }

    for (i = 0; i < x.cols; ++i) {
        if (layernorm_numeric_grad_check(x, gamma, beta, dy, epsilon, &beta[i], dbeta[i], eps, tol)
            != ML_STATUS_OK) {
            mat_free(&x);
            mat_free(&dy);
            mat_free(&dx);
            return ML_STATUS_ERROR;
        }
    }

    mat_free(&x);
    mat_free(&dy);
    mat_free(&dx);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_layernorm_backward_rejects_invalid_args(void) {
    mat_t x = mat_alloc(2, 3);
    mat_t dy = mat_alloc(2, 3);
    mat_t dx = mat_alloc(2, 3);
    mat_t wrong_dy = mat_alloc(2, 2);
    mat_t invalid;
    f32 gamma[3];
    f32 dgamma[3];
    f32 dbeta[3];
    f32 overlapping_grads[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int i;

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (x.data == NULL || dy.data == NULL || dx.data == NULL || wrong_dy.data == NULL) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < 3; ++i) {
        gamma[i] = 1.0f;
    }

    /* dy shape does not match x shape. */
    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, wrong_dy, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    /* invalid x shape. */
    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, invalid, gamma, dy, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    /* NULL gamma/dgamma/dbeta. */
    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, NULL, dy, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    if (mat_layernorm_rowwise_backward(dx, NULL, dbeta, x, gamma, dy, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    if (mat_layernorm_rowwise_backward(dx, dgamma, NULL, x, gamma, dy, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    /* epsilon <= 0. */
    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, 0.0f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    /* Backward outputs must not alias inputs or each other. */
    if (mat_layernorm_rowwise_backward(x, dgamma, dbeta, x, gamma, dy, 1e-5f) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dy, dgamma, dbeta, x, gamma, dy, 1e-5f) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dx, dgamma, dgamma, x, gamma, dy, 1e-5f) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dx, gamma, dbeta, x, gamma, dy, 1e-5f) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dx, &dx.data[1], dbeta, x, gamma, dy, 1e-5f) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, &dx.data[1], dy, 1e-5f) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dx, &x.data[1], dbeta, x, gamma, dy, 1e-5f) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dx, overlapping_grads, &overlapping_grads[1],
                                       x, gamma, dy, 1e-5f) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, -1e-5f) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, INFINITY) == ML_STATUS_OK ||
        mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, NAN) == ML_STATUS_OK) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    dx.data[0] = 8.0f;
    dgamma[0] = 7.0f;
    dbeta[0] = 6.0f;
    dy.data[0] = NAN;
    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, 1e-5f) != ML_STATUS_INVALID_STATE ||
        !near_f32(dx.data[0], 8.0f) || !near_f32(dgamma[0], 7.0f) || !near_f32(dbeta[0], 6.0f)) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }
    dy.data[0] = 0.0f;
    gamma[0] = INFINITY;
    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, 1e-5f) != ML_STATUS_INVALID_STATE ||
        !near_f32(dx.data[0], 8.0f) || !near_f32(dgamma[0], 7.0f) || !near_f32(dbeta[0], 6.0f)) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }
    gamma[0] = 1.0f;

    mat_zero(x);
    mat_zero(dy);
    mat_fill(dx, 8.0f);
    dy.data[2] = FLT_MAX;
    dy.data[5] = FLT_MAX;
    for (i = 0; i < 3; ++i) {
        gamma[i] = 0.0f;
        dgamma[i] = 7.0f;
        dbeta[i] = 6.0f;
    }
    if (mat_layernorm_rowwise_backward(dx, dgamma, dbeta, x, gamma, dy, 1e-5f) !=
            ML_STATUS_INVALID_STATE ||
        !near_f32(dx.data[0], 8.0f) || !near_f32(dx.data[5], 8.0f) ||
        !near_f32(dgamma[0], 7.0f) || !near_f32(dgamma[2], 7.0f) ||
        !near_f32(dbeta[0], 6.0f) || !near_f32(dbeta[2], 6.0f)) {
        mat_free(&x);
        mat_free(&dy);
        mat_free(&dx);
        mat_free(&wrong_dy);
        return ML_STATUS_ERROR;
    }

    mat_free(&x);
    mat_free(&dy);
    mat_free(&dx);
    mat_free(&wrong_dy);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_causal_attention_known_answer(void) {
    mat_t q = mat_alloc(2, 1);
    mat_t k = mat_alloc(2, 1);
    mat_t v = mat_alloc(2, 1);
    mat_t out = mat_alloc(2, 1);

    if (q.data == NULL || k.data == NULL || v.data == NULL || out.data == NULL) {
        mat_free(&q);
        mat_free(&k);
        mat_free(&v);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    /*
     * seq_len=2, d_head=1, d_v=1 (simplest hand-computable shape).
     * Q = [[1],[2]], K = [[1],[1]], V = [[10],[20]]. scale = 1/sqrt(1) = 1.
     *
     * Row 0 (i=0): only j=0 is unmasked (j<=i) -> softmax([1]) = [1] ->
     *   out[0] = 1*10 = 10
     * Row 1 (i=1): both j=0,1 unmasked, S = [Q1*K0, Q1*K1] = [2, 2] ->
     *   softmax([2,2]) = [0.5, 0.5] -> out[1] = 0.5*10 + 0.5*20 = 15
     */
    q.data[0] = 1.0f;
    q.data[1] = 2.0f;
    k.data[0] = 1.0f;
    k.data[1] = 1.0f;
    v.data[0] = 10.0f;
    v.data[1] = 20.0f;

    if (mat_causal_self_attention(out, q, k, v) != ML_STATUS_OK) {
        mat_free(&q);
        mat_free(&k);
        mat_free(&v);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(out.data[0], 10.0f) || !near_f32(out.data[1], 15.0f)) {
        mat_free(&q);
        mat_free(&k);
        mat_free(&v);
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    mat_free(&q);
    mat_free(&k);
    mat_free(&v);
    mat_free(&out);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_causal_attention_masks_future(void) {
    mat_t q = mat_alloc(3, 2);
    mat_t k_a = mat_alloc(3, 2);
    mat_t v_a = mat_alloc(3, 2);
    mat_t k_b = mat_alloc(3, 2);
    mat_t v_b = mat_alloc(3, 2);
    mat_t out_a = mat_alloc(3, 2);
    mat_t out_b = mat_alloc(3, 2);

    if (q.data == NULL || k_a.data == NULL || v_a.data == NULL || k_b.data == NULL ||
        v_b.data == NULL || out_a.data == NULL || out_b.data == NULL) {
        mat_free(&q);
        mat_free(&k_a);
        mat_free(&v_a);
        mat_free(&k_b);
        mat_free(&v_b);
        mat_free(&out_a);
        mat_free(&out_b);
        return ML_STATUS_ERROR;
    }

    q.data[0] = 1.0f; q.data[1] = 0.0f;
    q.data[2] = 0.0f; q.data[3] = 1.0f;
    q.data[4] = 1.0f; q.data[5] = 1.0f;

    /* K/V rows 0 and 1 identical between run A and run B; only row 2
     * (a future position relative to rows 0 and 1) differs drastically. */
    k_a.data[0] = 1.0f; k_a.data[1] = 0.0f;
    k_a.data[2] = 0.0f; k_a.data[3] = 1.0f;
    k_a.data[4] = 5.0f; k_a.data[5] = 5.0f;

    k_b.data[0] = 1.0f; k_b.data[1] = 0.0f;
    k_b.data[2] = 0.0f; k_b.data[3] = 1.0f;
    k_b.data[4] = -5.0f; k_b.data[5] = -5.0f;

    v_a.data[0] = 1.0f; v_a.data[1] = 2.0f;
    v_a.data[2] = 3.0f; v_a.data[3] = 4.0f;
    v_a.data[4] = 100.0f; v_a.data[5] = 100.0f;

    v_b.data[0] = 1.0f; v_b.data[1] = 2.0f;
    v_b.data[2] = 3.0f; v_b.data[3] = 4.0f;
    v_b.data[4] = -100.0f; v_b.data[5] = -100.0f;

    if (mat_causal_self_attention(out_a, q, k_a, v_a) != ML_STATUS_OK ||
        mat_causal_self_attention(out_b, q, k_b, v_b) != ML_STATUS_OK) {
        mat_free(&q);
        mat_free(&k_a);
        mat_free(&v_a);
        mat_free(&k_b);
        mat_free(&v_b);
        mat_free(&out_a);
        mat_free(&out_b);
        return ML_STATUS_ERROR;
    }

    /* Rows 0 and 1 must be identical: they can never attend to row 2. */
    if (!near_f32(out_a.data[0], out_b.data[0]) || !near_f32(out_a.data[1], out_b.data[1]) ||
        !near_f32(out_a.data[2], out_b.data[2]) || !near_f32(out_a.data[3], out_b.data[3])) {
        mat_free(&q);
        mat_free(&k_a);
        mat_free(&v_a);
        mat_free(&k_b);
        mat_free(&v_b);
        mat_free(&out_a);
        mat_free(&out_b);
        return ML_STATUS_ERROR;
    }

    /* Row 2 (index 4,5) DOES attend to itself, so it must differ between
     * runs -- otherwise this test would pass even with a broken/no-op
     * attention implementation. */
    if (near_f32(out_a.data[4], out_b.data[4]) && near_f32(out_a.data[5], out_b.data[5])) {
        mat_free(&q);
        mat_free(&k_a);
        mat_free(&v_a);
        mat_free(&k_b);
        mat_free(&v_b);
        mat_free(&out_a);
        mat_free(&out_b);
        return ML_STATUS_ERROR;
    }

    mat_free(&q);
    mat_free(&k_a);
    mat_free(&v_a);
    mat_free(&k_b);
    mat_free(&v_b);
    mat_free(&out_a);
    mat_free(&out_b);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_causal_attention_rejects_invalid_args(void) {
    mat_t q = mat_alloc(2, 2);
    mat_t k = mat_alloc(2, 2);
    mat_t v = mat_alloc(2, 2);
    mat_t out = mat_alloc(2, 2);
    mat_t wrong_rows_k = mat_alloc(3, 2);
    mat_t wrong_cols_k = mat_alloc(2, 3);
    mat_t wrong_cols_out = mat_alloc(2, 3);
    mat_t invalid;

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (q.data == NULL || k.data == NULL || v.data == NULL || out.data == NULL ||
        wrong_rows_k.data == NULL || wrong_cols_k.data == NULL || wrong_cols_out.data == NULL) {
        mat_free(&q);
        mat_free(&k);
        mat_free(&v);
        mat_free(&out);
        mat_free(&wrong_rows_k);
        mat_free(&wrong_cols_k);
        mat_free(&wrong_cols_out);
        return ML_STATUS_ERROR;
    }

    /* invalid input shape. */
    if (mat_causal_self_attention(out, invalid, k, v) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
        mat_free(&wrong_rows_k); mat_free(&wrong_cols_k); mat_free(&wrong_cols_out);
        return ML_STATUS_ERROR;
    }

    /* q.rows != k.rows. */
    if (mat_causal_self_attention(out, q, wrong_rows_k, v) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
        mat_free(&wrong_rows_k); mat_free(&wrong_cols_k); mat_free(&wrong_cols_out);
        return ML_STATUS_ERROR;
    }

    /* q.cols != k.cols. */
    if (mat_causal_self_attention(out, q, wrong_cols_k, v) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
        mat_free(&wrong_rows_k); mat_free(&wrong_cols_k); mat_free(&wrong_cols_out);
        return ML_STATUS_ERROR;
    }

    /* v.cols != out.cols. */
    if (mat_causal_self_attention(wrong_cols_out, q, k, v) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
        mat_free(&wrong_rows_k); mat_free(&wrong_cols_k); mat_free(&wrong_cols_out);
        return ML_STATUS_ERROR;
    }

    /* out must not overwrite an input that matmul still needs. */
    if (mat_causal_self_attention(q, q, k, v) == ML_STATUS_OK ||
        mat_causal_self_attention(k, q, k, v) == ML_STATUS_OK ||
        mat_causal_self_attention(v, q, k, v) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
        mat_free(&wrong_rows_k); mat_free(&wrong_cols_k); mat_free(&wrong_cols_out);
        return ML_STATUS_ERROR;
    }

    out.data[0] = 9.0f;
    v.data[0] = NAN;
    if (mat_causal_self_attention(out, q, k, v) != ML_STATUS_INVALID_STATE ||
        !near_f32(out.data[0], 9.0f)) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
        mat_free(&wrong_rows_k); mat_free(&wrong_cols_k); mat_free(&wrong_cols_out);
        return ML_STATUS_ERROR;
    }
    v.data[0] = 0.0f;

    q.data[0] = 1.0f;
    q.data[1] = 0.0f;
    q.data[2] = FLT_MAX;
    q.data[3] = 0.0f;
    k.data[0] = 0.0f;
    k.data[1] = 0.0f;
    k.data[2] = -2.0f;
    k.data[3] = 0.0f;
    mat_zero(v);
    mat_fill(out, 9.0f);
    if (mat_causal_self_attention(out, q, k, v) != ML_STATUS_INVALID_STATE ||
        !near_f32(out.data[0], 9.0f) || !near_f32(out.data[3], 9.0f)) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
        mat_free(&wrong_rows_k); mat_free(&wrong_cols_k); mat_free(&wrong_cols_out);
        return ML_STATUS_ERROR;
    }

    mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
    mat_free(&wrong_rows_k); mat_free(&wrong_cols_k); mat_free(&wrong_cols_out);
    return ML_STATUS_OK;
}

/*
 * L = sum(causal_self_attention(q,k,v) .* dout_fixed) -- same
 * fixed-upstream-gradient trick used by layernorm_test_scalar_loss, applied
 * here to gradient-check mat_causal_self_attention_backward.
 */
static ml_status attention_test_scalar_loss(mat_t q, mat_t k, mat_t v, mat_t dout, f32* out_loss) {
    mat_t out = mat_alloc(q.rows, v.cols);
    size_t i;
    size_t count;
    double sum;

    if (out.data == NULL) {
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    if (mat_causal_self_attention(out, q, k, v) != ML_STATUS_OK) {
        mat_free(&out);
        return ML_STATUS_ERROR;
    }

    count = (size_t)q.rows * (size_t)v.cols;
    sum = 0.0;
    for (i = 0; i < count; ++i) {
        sum += (double)out.data[i] * (double)dout.data[i];
    }

    *out_loss = (f32)sum;
    mat_free(&out);
    return ML_STATUS_OK;
}

static ml_status attention_numeric_grad_check(mat_t q, mat_t k, mat_t v, mat_t dout,
                                              f32* param_ptr, f32 analytic_grad, f32 eps, f32 tol) {
    const f32 original = *param_ptr;
    f32 loss_plus;
    f32 loss_minus;
    f32 numeric_grad;

    *param_ptr = original + eps;
    if (attention_test_scalar_loss(q, k, v, dout, &loss_plus) != ML_STATUS_OK) {
        *param_ptr = original;
        return ML_STATUS_ERROR;
    }

    *param_ptr = original - eps;
    if (attention_test_scalar_loss(q, k, v, dout, &loss_minus) != ML_STATUS_OK) {
        *param_ptr = original;
        return ML_STATUS_ERROR;
    }

    *param_ptr = original;

    numeric_grad = (loss_plus - loss_minus) / (2.0f * eps);

    if (fabs((double)numeric_grad - (double)analytic_grad) > (double)tol) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_tensor_test_causal_attention_backward_numerical_gradient_check(void) {
    /* seq_len=3, d_head=2, d_v=2: small enough to check every entry
     * exhaustively, big enough to exercise real causal masking (seq_len>1)
     * and a non-square Q/K vs V shape relationship if they ever diverge. */
    mat_t q = mat_alloc(3, 2);
    mat_t k = mat_alloc(3, 2);
    mat_t v = mat_alloc(3, 2);
    mat_t dout = mat_alloc(3, 2);
    mat_t dq = mat_alloc(3, 2);
    mat_t dk = mat_alloc(3, 2);
    mat_t dv = mat_alloc(3, 2);
    const f32 eps = 1e-3f;
    const f32 tol = 5e-2f;
    int i;

    if (q.data == NULL || k.data == NULL || v.data == NULL || dout.data == NULL ||
        dq.data == NULL || dk.data == NULL || dv.data == NULL) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        return ML_STATUS_ERROR;
    }

    /* Arbitrary, non-symmetric values. */
    q.data[0] = 0.5f;  q.data[1] = -1.0f; q.data[2] = 1.5f;  q.data[3] = 0.2f;
    q.data[4] = -0.7f; q.data[5] = 0.9f;

    k.data[0] = -0.3f; k.data[1] = 0.8f;  k.data[2] = 1.1f;  k.data[3] = -0.6f;
    k.data[4] = 0.4f;  k.data[5] = -1.2f;

    v.data[0] = 1.0f;  v.data[1] = 2.0f;  v.data[2] = -1.5f; v.data[3] = 0.5f;
    v.data[4] = 0.3f;  v.data[5] = -0.8f;

    dout.data[0] = 0.2f;  dout.data[1] = -0.4f; dout.data[2] = 0.6f;
    dout.data[3] = -0.1f; dout.data[4] = 0.3f;  dout.data[5] = -0.5f;

    if (mat_causal_self_attention_backward(dq, dk, dv, q, k, v, dout) != ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < q.rows * q.cols; ++i) {
        if (attention_numeric_grad_check(q, k, v, dout, &q.data[i], dq.data[i], eps, tol) != ML_STATUS_OK) {
            mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
            mat_free(&dq); mat_free(&dk); mat_free(&dv);
            return ML_STATUS_ERROR;
        }
    }

    for (i = 0; i < k.rows * k.cols; ++i) {
        if (attention_numeric_grad_check(q, k, v, dout, &k.data[i], dk.data[i], eps, tol) != ML_STATUS_OK) {
            mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
            mat_free(&dq); mat_free(&dk); mat_free(&dv);
            return ML_STATUS_ERROR;
        }
    }

    for (i = 0; i < v.rows * v.cols; ++i) {
        if (attention_numeric_grad_check(q, k, v, dout, &v.data[i], dv.data[i], eps, tol) != ML_STATUS_OK) {
            mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
            mat_free(&dq); mat_free(&dk); mat_free(&dv);
            return ML_STATUS_ERROR;
        }
    }

    mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
    mat_free(&dq); mat_free(&dk); mat_free(&dv);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_causal_attention_backward_rejects_invalid_args(void) {
    mat_t q = mat_alloc(2, 2);
    mat_t k = mat_alloc(2, 2);
    mat_t v = mat_alloc(2, 2);
    mat_t dout = mat_alloc(2, 2);
    mat_t dq = mat_alloc(2, 2);
    mat_t dk = mat_alloc(2, 2);
    mat_t dv = mat_alloc(2, 2);
    mat_t wrong_dq = mat_alloc(2, 3);
    mat_t wrong_dout = mat_alloc(2, 3);
    mat_t invalid;

    invalid.data = NULL;
    invalid.rows = 0;
    invalid.cols = 0;

    if (q.data == NULL || k.data == NULL || v.data == NULL || dout.data == NULL ||
        dq.data == NULL || dk.data == NULL || dv.data == NULL ||
        wrong_dq.data == NULL || wrong_dout.data == NULL) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        mat_free(&wrong_dq); mat_free(&wrong_dout);
        return ML_STATUS_ERROR;
    }

    /* invalid q shape. */
    if (mat_causal_self_attention_backward(dq, dk, dv, invalid, k, v, dout) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        mat_free(&wrong_dq); mat_free(&wrong_dout);
        return ML_STATUS_ERROR;
    }

    /* dq shape doesn't match q shape. */
    if (mat_causal_self_attention_backward(wrong_dq, dk, dv, q, k, v, dout) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        mat_free(&wrong_dq); mat_free(&wrong_dout);
        return ML_STATUS_ERROR;
    }

    /* dout shape doesn't match q.rows x v.cols. */
    if (mat_causal_self_attention_backward(dq, dk, dv, q, k, v, wrong_dout) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        mat_free(&wrong_dq); mat_free(&wrong_dout);
        return ML_STATUS_ERROR;
    }

    /* Gradient outputs must be distinct and must not overwrite inputs. */
    if (mat_causal_self_attention_backward(dq, dq, dv, q, k, v, dout) == ML_STATUS_OK ||
        mat_causal_self_attention_backward(q, dk, dv, q, k, v, dout) == ML_STATUS_OK ||
        mat_causal_self_attention_backward(dout, dk, dv, q, k, v, dout) == ML_STATUS_OK) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        mat_free(&wrong_dq); mat_free(&wrong_dout);
        return ML_STATUS_ERROR;
    }

    dq.data[0] = 7.0f;
    dk.data[0] = 8.0f;
    dv.data[0] = 9.0f;
    dout.data[0] = INFINITY;
    if (mat_causal_self_attention_backward(dq, dk, dv, q, k, v, dout) != ML_STATUS_INVALID_STATE ||
        !near_f32(dq.data[0], 7.0f) || !near_f32(dk.data[0], 8.0f) ||
        !near_f32(dv.data[0], 9.0f)) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        mat_free(&wrong_dq); mat_free(&wrong_dout);
        return ML_STATUS_ERROR;
    }
    dout.data[0] = 0.0f;

    q.data[0] = 1.0f;
    q.data[1] = 0.0f;
    q.data[2] = 1.0f;
    q.data[3] = 0.0f;
    k.data[0] = 100.0f;
    k.data[1] = 0.0f;
    k.data[2] = -100.0f;
    k.data[3] = 0.0f;
    mat_zero(v);
    mat_zero(dout);
    dout.data[0] = FLT_MAX;
    dout.data[2] = FLT_MAX;
    mat_fill(dq, 7.0f);
    mat_fill(dk, 8.0f);
    mat_fill(dv, 9.0f);
    if (mat_causal_self_attention_backward(dq, dk, dv, q, k, v, dout) !=
            ML_STATUS_INVALID_STATE ||
        !near_f32(dq.data[0], 7.0f) || !near_f32(dq.data[3], 7.0f) ||
        !near_f32(dk.data[0], 8.0f) || !near_f32(dk.data[3], 8.0f) ||
        !near_f32(dv.data[0], 9.0f) || !near_f32(dv.data[3], 9.0f)) {
        mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
        mat_free(&dq); mat_free(&dk); mat_free(&dv);
        mat_free(&wrong_dq); mat_free(&wrong_dout);
        return ML_STATUS_ERROR;
    }

    mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&dout);
    mat_free(&dq); mat_free(&dk); mat_free(&dv);
    mat_free(&wrong_dq); mat_free(&wrong_dout);
    return ML_STATUS_OK;
}

static ml_status top_tensor_test_topk_mask_rejects_nonfinite_atomically(void) {
    mat_t logits = mat_alloc(1, 3);

    if (logits.data == NULL) {
        return ML_STATUS_ERROR;
    }

    logits.data[0] = 1.0f;
    logits.data[1] = NAN;
    logits.data[2] = 3.0f;

    if (mat_topk_mask_inplace(logits, 1) != ML_STATUS_INVALID_STATE ||
        !near_f32(logits.data[0], 1.0f) || !isnan((double)logits.data[1]) ||
        !near_f32(logits.data[2], 3.0f)) {
        mat_free(&logits);
        return ML_STATUS_ERROR;
    }

    mat_free(&logits);
    return ML_STATUS_OK;
}

ml_status top_run_tensor_tests(void) {
    ml_print_separator();
    printf("Running top_tensor tests...\n");
    ml_print_separator();

    if (top_tensor_test_alloc_free() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor alloc-free", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_zero_fill_copy() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor zero-fill-copy", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_matmul_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor matmul-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_relu_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor relu-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_bias_rowwise() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor bias-rowwise", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_stats_and_finite() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor stats-finite", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_shape_mismatch() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor shape-mismatch", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_matmul_and_transpose_reject_aliases() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor matmul-transpose-reject-aliases", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_matmul_rejects_nonfinite_atomically() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor matmul-rejects-nonfinite-atomically", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_transpose_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor transpose-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_transpose_shape_mismatch() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor transpose-shape-mismatch", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_uniform_row() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor softmax-uniform-row", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_sums_to_one() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor softmax-sums-to-one", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_cross_entropy_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor cross-entropy-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_cross_entropy_rejects_bad_target() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor cross-entropy-rejects-bad-target", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_cross_entropy_backward_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor softmax-cross-entropy-backward-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_relu_backward_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor relu-backward-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_bias_grad_rowwise_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor bias-grad-rowwise-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_axpy_inplace_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor axpy-inplace-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_axpy_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor axpy-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_alloc_rejects_invalid_dims() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor alloc-rejects-invalid-dims", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_alloc_rejects_overflow() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor alloc-rejects-overflow", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_copy_shape_mismatch() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor copy-shape-mismatch", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_copy_supports_overlapping_views() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor copy-supports-overlapping-views", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_bias_rowwise_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor bias-rowwise-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_rejects_invalid_shape() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor softmax-rejects-invalid-shape", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_rejects_nonfinite_atomically() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor softmax-rejects-nonfinite-atomically", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_cross_entropy_rejects_target_count_mismatch() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor cross-entropy-rejects-target-count-mismatch", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_cross_entropy_rejects_null_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor cross-entropy-rejects-null-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_cross_entropy_rejects_zero_probability() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor cross-entropy-rejects-zero-probability", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_cross_entropy_rejects_invalid_probability() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor cross-entropy-rejects-invalid-probability", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_cross_entropy_rejects_output_aliases() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor cross-entropy-rejects-output-aliases", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_cross_entropy_backward_rejects_bad_shapes() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor softmax-cross-entropy-backward-rejects-bad-shapes", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_cross_entropy_backward_rejects_invalid_input_atomically() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor softmax-cross-entropy-backward-atomic-invalid-input",
                              ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_cross_entropy_backward_rejects_aliases() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor softmax-cross-entropy-backward-rejects-aliases",
                              ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_relu_backward_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor relu-backward-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_bias_grad_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor bias-grad-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_fill_uniform_random_in_range() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor fill-uniform-random-in-range", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_fill_uniform_random_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor fill-uniform-random-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_scale_inplace_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor scale-inplace-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_scale_inplace_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor scale-inplace-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_topk_mask_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor topk-mask-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_topk_mask_no_restriction() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor topk-mask-no-restriction", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_topk_mask_composes_with_softmax() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor topk-mask-composes-with-softmax", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_topk_mask_rejects_invalid_shape() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor topk-mask-rejects-invalid-shape", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_topk_mask_rejects_nonfinite_atomically() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor topk-mask-rejects-nonfinite-atomically", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_sample_multinomial_all_mass_one_class() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor sample-multinomial-all-mass-one-class", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_sample_multinomial_deterministic_given_seed() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor sample-multinomial-deterministic-given-seed", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_sample_multinomial_matches_distribution() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor sample-multinomial-matches-distribution", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_sample_multinomial_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor sample-multinomial-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_sample_multinomial_rounding_fallback_skips_zero_tail() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor sample-multinomial-skips-zero-tail", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_stats_f32_edge_cases() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor stats-f32-edge-cases", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_all_finite_f32_edge_cases() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor all-finite-f32-edge-cases", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_embedding_lookup_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor embedding-lookup-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_embedding_lookup_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor embedding-lookup-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_embedding_backward_accumulates_repeated_index() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor embedding-backward-accumulates-repeated-index", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_embedding_backward_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor embedding-backward-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_embedding_lookup_then_backward_round_trip() != ML_STATUS_OK) {
        ml_print_test_summary("top_tensor embedding-lookup-then-backward-round-trip", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("top_tensor tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}

ml_status top_run_transformer_foundation_tests(void) {
    ml_print_separator();
    printf("Running transformer foundation tests...\n");
    ml_print_separator();

    if (top_tensor_test_softmax_backward_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation softmax-backward-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_softmax_backward_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation softmax-backward-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_layernorm_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation layernorm-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_layernorm_constant_row() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation layernorm-constant-row", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_layernorm_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation layernorm-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_layernorm_backward_numerical_gradient_check() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation layernorm-backward-numerical-gradient-check",
                              ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_layernorm_backward_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation layernorm-backward-rejects-invalid-args",
                              ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_causal_attention_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation causal-attention-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_causal_attention_masks_future() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation causal-attention-masks-future", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_causal_attention_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation causal-attention-rejects-invalid-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_causal_attention_backward_numerical_gradient_check() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation causal-attention-backward-numerical-gradient-check",
                              ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_tensor_test_causal_attention_backward_rejects_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("transformer foundation causal-attention-backward-rejects-invalid-args",
                              ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("transformer foundation tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
