#include "top_tensor.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int mat_dimensions_are_valid(int rows, int cols) {
    size_t count;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if ((size_t)rows > ((size_t)-1) / (size_t)cols) {
        return 0;
    }

    count = (size_t)rows * (size_t)cols;
    return count <= ((size_t)-1) / sizeof(f32);
}

static int mat_has_valid_shape(mat_t m) {
    return m.data != NULL && mat_dimensions_are_valid(m.rows, m.cols);
}

static size_t mat_count(mat_t m) {
    return (size_t)m.rows * (size_t)m.cols;
}

static int memory_ranges_overlap(const void* a, size_t a_bytes,
                                 const void* b, size_t b_bytes) {
    const uintptr_t a_addr = (uintptr_t)a;
    const uintptr_t b_addr = (uintptr_t)b;

    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }

    if (a_addr <= b_addr) {
        return b_addr - a_addr < a_bytes;
    }

    return a_addr - b_addr < b_bytes;
}

static int mat_ranges_overlap(mat_t a, mat_t b) {
    return memory_ranges_overlap(a.data, mat_count(a) * sizeof(f32),
                                 b.data, mat_count(b) * sizeof(f32));
}

mat_t mat_alloc(int rows, int cols) {
    mat_t m;
    size_t count;

    m.data = NULL;
    m.rows = 0;
    m.cols = 0;

    if (!mat_dimensions_are_valid(rows, cols)) {
        return m;
    }

    count = (size_t)rows * (size_t)cols;

    m.data = (f32*)calloc(count, sizeof(f32));
    if (m.data == NULL) {
        return m;
    }

    m.rows = rows;
    m.cols = cols;

    return m;
}

void mat_free(mat_t* m) {
    if (m == NULL) {
        return;
    }

    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

void mat_zero(mat_t m) {
    if (!mat_has_valid_shape(m)) {
        return;
    }

    memset(m.data, 0, mat_count(m) * sizeof(f32));
}

void mat_fill(mat_t m, f32 value) {
    size_t i;
    size_t count;

    if (!mat_has_valid_shape(m)) {
        return;
    }

    count = mat_count(m);

    for (i = 0; i < count; ++i) {
        m.data[i] = value;
    }
}

ml_status mat_copy(mat_t dst, mat_t src) {
    size_t count;

    if (!mat_has_valid_shape(dst) || !mat_has_valid_shape(src)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (dst.rows != src.rows || dst.cols != src.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    count = mat_count(src);
    memmove(dst.data, src.data, count * sizeof(f32));

    return ML_STATUS_OK;
}

ml_status mat_add_bias_rowwise(mat_t y, const f32* b) {
    int r;
    int c;
    size_t matrix_bytes;
    size_t bias_bytes;

    if (!mat_has_valid_shape(y) || b == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    matrix_bytes = mat_count(y) * sizeof(f32);
    bias_bytes = (size_t)y.cols * sizeof(f32);
    if (memory_ranges_overlap(y.data, matrix_bytes, b, bias_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(y.data, mat_count(y)) ||
        !all_finite_f32(b, (size_t)y.cols)) {
        return ML_STATUS_INVALID_STATE;
    }

    for (r = 0; r < y.rows; ++r) {
        for (c = 0; c < y.cols; ++c) {
            const size_t index = (size_t)r * (size_t)y.cols + (size_t)c;
            const double updated = (double)y.data[index] + (double)b[c];

            if (!isfinite(updated) || updated > (double)FLT_MAX || updated < -(double)FLT_MAX) {
                return ML_STATUS_INVALID_STATE;
            }
        }
    }

    for (r = 0; r < y.rows; ++r) {
        for (c = 0; c < y.cols; ++c) {
            const size_t index = (size_t)r * (size_t)y.cols + (size_t)c;
            y.data[index] = (f32)((double)y.data[index] + (double)b[c]);
        }
    }

    return ML_STATUS_OK;
}

void mat_relu_inplace(mat_t y) {
    size_t i;
    size_t count;

    if (!mat_has_valid_shape(y)) {
        return;
    }

    count = mat_count(y);

    for (i = 0; i < count; ++i) {
        if (y.data[i] < 0.0f) {
            y.data[i] = 0.0f;
        }
    }
}

ml_status mat_matmul(mat_t y, mat_t a, mat_t b) {
    int r;
    int c;
    int k;

    if (!mat_has_valid_shape(y) || !mat_has_valid_shape(a) || !mat_has_valid_shape(b)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (a.cols != b.rows || y.rows != a.rows || y.cols != b.cols ||
        mat_ranges_overlap(y, a) || mat_ranges_overlap(y, b)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(a.data, mat_count(a)) ||
        !all_finite_f32(b.data, mat_count(b))) {
        return ML_STATUS_INVALID_STATE;
    }

    /* Preflight the complete product so numeric failure leaves y unchanged. */
    for (r = 0; r < y.rows; ++r) {
        for (c = 0; c < y.cols; ++c) {
            double sum = 0.0;

            for (k = 0; k < a.cols; ++k) {
                const f32 av = a.data[(size_t)r * (size_t)a.cols + (size_t)k];
                const f32 bv = b.data[(size_t)k * (size_t)b.cols + (size_t)c];

                sum += (double)av * (double)bv;
            }

            if (!isfinite(sum) || sum > (double)FLT_MAX || sum < -(double)FLT_MAX) {
                return ML_STATUS_INVALID_STATE;
            }
        }
    }

    for (r = 0; r < y.rows; ++r) {
        for (c = 0; c < y.cols; ++c) {
            double sum = 0.0;

            for (k = 0; k < a.cols; ++k) {
                const f32 av = a.data[(size_t)r * (size_t)a.cols + (size_t)k];
                const f32 bv = b.data[(size_t)k * (size_t)b.cols + (size_t)c];

                sum += (double)av * (double)bv;
            }

            y.data[(size_t)r * (size_t)y.cols + (size_t)c] = (f32)sum;
        }
    }

    return ML_STATUS_OK;
}

ml_status mat_transpose(mat_t dst, mat_t src) {
    int r;
    int c;

    if (!mat_has_valid_shape(dst) || !mat_has_valid_shape(src)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (dst.rows != src.cols || dst.cols != src.rows || mat_ranges_overlap(dst, src)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (r = 0; r < src.rows; ++r) {
        for (c = 0; c < src.cols; ++c) {
            const f32 v = src.data[(size_t)r * (size_t)src.cols + (size_t)c];

            dst.data[(size_t)c * (size_t)dst.cols + (size_t)r] = v;
        }
    }

    return ML_STATUS_OK;
}

ml_status mat_softmax_rowwise_inplace(mat_t y) {
    int r;
    int c;

    if (!mat_has_valid_shape(y)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    /* Validate every row before mutating any row. -INFINITY is the supported
     * top-k mask value, but each row still needs at least one finite logit. */
    for (r = 0; r < y.rows; ++r) {
        const f32* row = &y.data[(size_t)r * (size_t)y.cols];
        int has_finite = 0;

        for (c = 0; c < y.cols; ++c) {
            if (isnan((double)row[c]) || row[c] == INFINITY) {
                return ML_STATUS_ERROR;
            }
            if (isfinite((double)row[c])) {
                has_finite = 1;
            }
        }

        if (!has_finite) {
            return ML_STATUS_ERROR;
        }
    }

    for (r = 0; r < y.rows; ++r) {
        f32* row = &y.data[(size_t)r * (size_t)y.cols];
        double sum;
        f32 max_val = row[0];

        for (c = 1; c < y.cols; ++c) {
            if (row[c] > max_val) {
                max_val = row[c];
            }
        }

        sum = 0.0;
        for (c = 0; c < y.cols; ++c) {
            const double e = exp((double)(row[c] - max_val));

            row[c] = (f32)e;
            sum += e;
        }

        if (!(sum > 0.0)) {
            return ML_STATUS_ERROR;
        }

        for (c = 0; c < y.cols; ++c) {
            row[c] = (f32)((double)row[c] / sum);
        }
    }

    return ML_STATUS_OK;
}

ml_status mat_softmax_rowwise_backward(mat_t dx, mat_t y, mat_t dy) {
    int r;
    int c;

    if (!mat_has_valid_shape(dx) || !mat_has_valid_shape(y) || !mat_has_valid_shape(dy)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (dx.rows != y.rows || dx.cols != y.cols || dx.rows != dy.rows || dx.cols != dy.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (mat_ranges_overlap(dx, y) || mat_ranges_overlap(dx, dy)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(y.data, mat_count(y)) ||
        !all_finite_f32(dy.data, mat_count(dy))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (r = 0; r < y.rows; ++r) {
        const f32* row_y = &y.data[(size_t)r * (size_t)y.cols];
        double probability_sum = 0.0;

        for (c = 0; c < y.cols; ++c) {
            if (row_y[c] < 0.0f || row_y[c] > 1.0f) {
                return ML_STATUS_INVALID_ARGUMENT;
            }
            probability_sum += (double)row_y[c];
        }

        if (fabs(probability_sum - 1.0) > 1e-4) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    for (r = 0; r < y.rows; ++r) {
        const f32* row_y = &y.data[(size_t)r * (size_t)y.cols];
        const f32* row_dy = &dy.data[(size_t)r * (size_t)dy.cols];
        double row_dot = 0.0;

        for (c = 0; c < y.cols; ++c) {
            row_dot += (double)row_y[c] * (double)row_dy[c];
        }

        for (c = 0; c < y.cols; ++c) {
            const double result =
                (double)row_y[c] * ((double)row_dy[c] - row_dot);

            if (!isfinite(result) || result > (double)FLT_MAX || result < -(double)FLT_MAX) {
                return ML_STATUS_INVALID_STATE;
            }
        }
    }

    for (r = 0; r < y.rows; ++r) {
        const f32* row_y = &y.data[(size_t)r * (size_t)y.cols];
        const f32* row_dy = &dy.data[(size_t)r * (size_t)dy.cols];
        f32* row_dx = &dx.data[(size_t)r * (size_t)dx.cols];
        double row_dot = 0.0;

        for (c = 0; c < y.cols; ++c) {
            row_dot += (double)row_y[c] * (double)row_dy[c];
        }

        for (c = 0; c < y.cols; ++c) {
            row_dx[c] = (f32)((double)row_y[c] * ((double)row_dy[c] - row_dot));
        }
    }

    return ML_STATUS_OK;
}

ml_status mat_cross_entropy_loss_from_probs(mat_t probs,
                                            const uint8_t* targets,
                                            size_t target_count,
                                            f32* out_loss) {
    int r;
    double sum;

    if (!mat_has_valid_shape(probs) || targets == NULL || out_loss == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (target_count != (size_t)probs.rows) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (memory_ranges_overlap(out_loss, sizeof(*out_loss),
                              probs.data, mat_count(probs) * sizeof(f32)) ||
        memory_ranges_overlap(out_loss, sizeof(*out_loss), targets, target_count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (r = 0; r < probs.rows; ++r) {
        double row_sum = 0.0;
        int c;

        for (c = 0; c < probs.cols; ++c) {
            const f32 p = probs.data[(size_t)r * (size_t)probs.cols + (size_t)c];

            if (!isfinite((double)p) || p < 0.0f || p > 1.0f) {
                return ML_STATUS_INVALID_ARGUMENT;
            }
            row_sum += (double)p;
        }

        if (fabs(row_sum - 1.0) > 1e-4) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    sum = 0.0;
    for (r = 0; r < probs.rows; ++r) {
        const uint8_t target_class = targets[r];
        f32 p;

        if ((int)target_class >= probs.cols) {
            return ML_STATUS_INVALID_ARGUMENT;
        }

        p = probs.data[(size_t)r * (size_t)probs.cols + (size_t)target_class];

        if (!(p > 0.0f)) {
            return ML_STATUS_ERROR;
        }

        sum += -log((double)p);
    }

    *out_loss = (f32)(sum / (double)probs.rows);

    return ML_STATUS_OK;
}

ml_status mat_softmax_cross_entropy_backward(mat_t probs,
                                             const uint8_t* targets,
                                             size_t target_count,
                                             mat_t grad_out) {
    int r;
    int c;

    if (!mat_has_valid_shape(probs) || !mat_has_valid_shape(grad_out) || targets == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (target_count != (size_t)probs.rows) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (grad_out.rows != probs.rows || grad_out.cols != probs.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (mat_ranges_overlap(grad_out, probs) ||
        memory_ranges_overlap(grad_out.data, mat_count(grad_out) * sizeof(f32),
                              targets, target_count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (r = 0; r < probs.rows; ++r) {
        if ((int)targets[r] >= probs.cols) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    for (r = 0; r < probs.rows; ++r) {
        double row_sum = 0.0;

        for (c = 0; c < probs.cols; ++c) {
            const f32 p = probs.data[(size_t)r * (size_t)probs.cols + (size_t)c];

            if (!isfinite((double)p) || p < 0.0f || p > 1.0f) {
                return ML_STATUS_INVALID_ARGUMENT;
            }
            row_sum += (double)p;
        }

        if (fabs(row_sum - 1.0) > 1e-4) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    for (r = 0; r < probs.rows; ++r) {
        const uint8_t target_class = targets[r];

        for (c = 0; c < probs.cols; ++c) {
            const f32 p = probs.data[(size_t)r * (size_t)probs.cols + (size_t)c];
            const f32 onehot = (c == (int)target_class) ? 1.0f : 0.0f;

            grad_out.data[(size_t)r * (size_t)grad_out.cols + (size_t)c] =
                (p - onehot) / (f32)probs.rows;
        }
    }

    return ML_STATUS_OK;
}

ml_status mat_relu_backward(mat_t dx, mat_t y, mat_t dy) {
    size_t i;
    size_t count;

    if (!mat_has_valid_shape(dx) || !mat_has_valid_shape(y) || !mat_has_valid_shape(dy)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (dx.rows != y.rows || dx.cols != y.cols || dx.rows != dy.rows || dx.cols != dy.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (mat_ranges_overlap(dx, y) || mat_ranges_overlap(dx, dy)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(y.data, mat_count(y)) ||
        !all_finite_f32(dy.data, mat_count(dy))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    count = mat_count(dx);

    for (i = 0; i < count; ++i) {
        dx.data[i] = (y.data[i] > 0.0f) ? dy.data[i] : 0.0f;
    }

    return ML_STATUS_OK;
}

ml_status mat_bias_grad_rowwise(mat_t dy, f32* out_bias_grad) {
    int r;
    int c;
    size_t matrix_bytes;
    size_t bias_bytes;

    if (!mat_has_valid_shape(dy) || out_bias_grad == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    matrix_bytes = mat_count(dy) * sizeof(f32);
    bias_bytes = (size_t)dy.cols * sizeof(f32);
    if (memory_ranges_overlap(dy.data, matrix_bytes, out_bias_grad, bias_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(dy.data, mat_count(dy))) {
        return ML_STATUS_INVALID_STATE;
    }

    /* Preflight every reduction so a late overflowing column cannot leave a
     * partially updated output buffer. */
    for (c = 0; c < dy.cols; ++c) {
        double sum = 0.0;

        for (r = 0; r < dy.rows; ++r) {
            sum += (double)dy.data[(size_t)r * (size_t)dy.cols + (size_t)c];
        }

        if (!isfinite(sum) || sum > (double)FLT_MAX || sum < -(double)FLT_MAX) {
            return ML_STATUS_INVALID_STATE;
        }
    }

    /* Accumulate in double, matching matmul and cross-entropy reductions. */
    for (c = 0; c < dy.cols; ++c) {
        double sum = 0.0;

        for (r = 0; r < dy.rows; ++r) {
            sum += (double)dy.data[(size_t)r * (size_t)dy.cols + (size_t)c];
        }

        out_bias_grad[c] = (f32)sum;
    }

    return ML_STATUS_OK;
}

ml_status mat_axpy_inplace(mat_t y, f32 alpha, mat_t x) {
    size_t i;
    size_t count;

    if (!mat_has_valid_shape(y) || !mat_has_valid_shape(x)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (y.rows != x.rows || y.cols != x.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!isfinite((double)alpha)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (y.data != x.data && mat_ranges_overlap(y, x)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(y.data, mat_count(y)) ||
        !all_finite_f32(x.data, mat_count(x))) {
        return ML_STATUS_INVALID_STATE;
    }

    count = mat_count(y);

    for (i = 0; i < count; ++i) {
        const double updated = (double)y.data[i] + (double)alpha * (double)x.data[i];

        if (!isfinite(updated) || updated > (double)FLT_MAX || updated < -(double)FLT_MAX) {
            return ML_STATUS_INVALID_STATE;
        }
    }

    for (i = 0; i < count; ++i) {
        y.data[i] = (f32)((double)y.data[i] + (double)alpha * (double)x.data[i]);
    }

    return ML_STATUS_OK;
}

ml_status mat_scale_inplace(mat_t m, f32 factor) {
    size_t i;
    size_t count;

    if (!mat_has_valid_shape(m)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!isfinite((double)factor)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(m.data, mat_count(m))) {
        return ML_STATUS_INVALID_STATE;
    }

    count = mat_count(m);

    for (i = 0; i < count; ++i) {
        const double updated = (double)m.data[i] * (double)factor;

        if (!isfinite(updated) || updated > (double)FLT_MAX || updated < -(double)FLT_MAX) {
            return ML_STATUS_INVALID_STATE;
        }
    }

    for (i = 0; i < count; ++i) {
        m.data[i] = (f32)((double)m.data[i] * (double)factor);
    }

    return ML_STATUS_OK;
}

static int compare_f32_desc(const void* a, const void* b) {
    const f32 fa = *(const f32*)a;
    const f32 fb = *(const f32*)b;

    if (fa < fb) {
        return 1;
    }

    if (fa > fb) {
        return -1;
    }

    return 0;
}

ml_status mat_topk_mask_inplace(mat_t logits, int k) {
    int r;
    int c;
    size_t count;
    f32* scratch;

    if (!mat_has_valid_shape(logits)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    count = mat_count(logits);
    if (!all_finite_f32(logits.data, count)) {
        return ML_STATUS_INVALID_STATE;
    }

    if (k <= 0 || k >= logits.cols) {
        return ML_STATUS_OK;
    }

    if ((size_t)logits.cols > SIZE_MAX / sizeof(f32)) {
        return ML_STATUS_ERROR;
    }

    scratch = (f32*)malloc((size_t)logits.cols * sizeof(f32));
    if (scratch == NULL) {
        return ML_STATUS_ERROR;
    }

    for (r = 0; r < logits.rows; ++r) {
        f32* row = &logits.data[(size_t)r * (size_t)logits.cols];
        f32 threshold;

        memcpy(scratch, row, (size_t)logits.cols * sizeof(f32));
        qsort(scratch, (size_t)logits.cols, sizeof(f32), compare_f32_desc);
        threshold = scratch[k - 1];

        for (c = 0; c < logits.cols; ++c) {
            if (row[c] < threshold) {
                row[c] = -INFINITY;
            }
        }
    }

    free(scratch);
    return ML_STATUS_OK;
}

ml_status mat_sample_row_multinomial(mat_t probs, int row, ml_rng* rng, int* out_index) {
    double u;
    double cumsum;
    double total;
    int c;
    int last_positive;

    if (!mat_has_valid_shape(probs) || rng == NULL || out_index == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (row < 0 || row >= probs.rows) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (memory_ranges_overlap(probs.data, mat_count(probs) * sizeof(f32),
                              rng, sizeof(*rng)) ||
        memory_ranges_overlap(probs.data, mat_count(probs) * sizeof(f32),
                              out_index, sizeof(*out_index)) ||
        memory_ranges_overlap(rng, sizeof(*rng), out_index, sizeof(*out_index))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    total = 0.0;
    last_positive = -1;
    for (c = 0; c < probs.cols; ++c) {
        const f32 p = probs.data[(size_t)row * (size_t)probs.cols + (size_t)c];

        if (!isfinite((double)p) || p < 0.0f || p > 1.0f) {
            return ML_STATUS_INVALID_STATE;
        }

        total += (double)p;
        if (p > 0.0f) {
            last_positive = c;
        }
    }

    if (last_positive < 0 || fabs(total - 1.0) > 1e-4) {
        return ML_STATUS_INVALID_STATE;
    }

    if (!ml_rng_next_unit_f64(rng, &u)) {
        return ML_STATUS_ERROR;
    }

    cumsum = 0.0;
    for (c = 0; c < probs.cols; ++c) {
        cumsum += (double)probs.data[(size_t)row * (size_t)probs.cols + (size_t)c];

        if (u < cumsum) {
            *out_index = c;
            return ML_STATUS_OK;
        }
    }

    /* Float rounding fallback: choose the final class with positive mass. */
    *out_index = last_positive;
    return ML_STATUS_OK;
}

ml_status mat_fill_uniform_random(mat_t m, ml_rng* rng, f32 low, f32 high) {
    size_t i;
    size_t count;

    if (!mat_has_valid_shape(m) || rng == NULL ||
        !isfinite((double)low) || !isfinite((double)high) || !(low < high)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    count = mat_count(m);

    if (memory_ranges_overlap(m.data, count * sizeof(f32), rng, sizeof(*rng))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (i = 0; i < count; ++i) {
        double u;
        f32 sample;

        if (!ml_rng_next_unit_f64(rng, &u)) {
            return ML_STATUS_ERROR;
        }

        sample = (f32)((double)low + u * ((double)high - (double)low));
        if (!(sample < high)) {
            sample = nextafterf(high, low);
        }
        m.data[i] = sample;
    }

    return ML_STATUS_OK;
}

ml_status mat_embedding_lookup(mat_t out,
                               mat_t table,
                               const uint8_t* indices,
                               size_t index_count) {
    size_t i;

    if (!mat_has_valid_shape(out) || !mat_has_valid_shape(table) || indices == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if ((size_t)out.rows != index_count || out.cols != table.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (mat_ranges_overlap(out, table)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (memory_ranges_overlap(out.data, mat_count(out) * sizeof(f32),
                              indices, index_count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (i = 0; i < index_count; ++i) {
        if ((int)indices[i] >= table.rows) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    if (!all_finite_f32(table.data, mat_count(table))) {
        return ML_STATUS_INVALID_STATE;
    }

    for (i = 0; i < index_count; ++i) {
        const uint8_t idx = indices[i];
        int c;

        for (c = 0; c < table.cols; ++c) {
            out.data[i * (size_t)out.cols + (size_t)c] =
                table.data[(size_t)idx * (size_t)table.cols + (size_t)c];
        }
    }

    return ML_STATUS_OK;
}

ml_status mat_embedding_backward(mat_t d_table,
                                 const uint8_t* indices,
                                 size_t index_count,
                                 mat_t d_out) {
    enum { EMBEDDING_INDEX_CAPACITY = 256 };
    double row_sums[EMBEDDING_INDEX_CAPACITY];
    size_t i;
    int c;
    int r;

    if (!mat_has_valid_shape(d_table) || !mat_has_valid_shape(d_out) || indices == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if ((size_t)d_out.rows != index_count || d_out.cols != d_table.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (mat_ranges_overlap(d_table, d_out)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (memory_ranges_overlap(d_table.data, mat_count(d_table) * sizeof(f32),
                              indices, index_count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (i = 0; i < index_count; ++i) {
        if ((int)indices[i] >= d_table.rows) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    if (!all_finite_f32(d_table.data, mat_count(d_table)) ||
        !all_finite_f32(d_out.data, mat_count(d_out))) {
        return ML_STATUS_INVALID_STATE;
    }

    /* Preflight the aggregate update for every feature. A byte index can
     * address at most 256 rows, so the accumulator has fixed bounded size. */
    for (c = 0; c < d_table.cols; ++c) {
        memset(row_sums, 0, sizeof(row_sums));

        for (i = 0; i < index_count; ++i) {
            row_sums[indices[i]] +=
                (double)d_out.data[i * (size_t)d_out.cols + (size_t)c];
        }

        for (r = 0; r < d_table.rows && r < EMBEDDING_INDEX_CAPACITY; ++r) {
            const double updated =
                (double)d_table.data[(size_t)r * (size_t)d_table.cols + (size_t)c] +
                row_sums[r];

            if (!isfinite(updated) || updated > (double)FLT_MAX || updated < -(double)FLT_MAX) {
                return ML_STATUS_INVALID_STATE;
            }
        }
    }

    for (c = 0; c < d_table.cols; ++c) {
        memset(row_sums, 0, sizeof(row_sums));

        for (i = 0; i < index_count; ++i) {
            row_sums[indices[i]] +=
                (double)d_out.data[i * (size_t)d_out.cols + (size_t)c];
        }

        for (r = 0; r < d_table.rows && r < EMBEDDING_INDEX_CAPACITY; ++r) {
            if (row_sums[r] != 0.0) {
                const size_t table_index =
                    (size_t)r * (size_t)d_table.cols + (size_t)c;
                d_table.data[table_index] =
                    (f32)((double)d_table.data[table_index] + row_sums[r]);
            }
        }
    }

    return ML_STATUS_OK;
}

ml_status mat_layernorm_rowwise(mat_t out, mat_t x, const f32* gamma, const f32* beta, f32 epsilon) {
    int r;
    int c;
    f32* staged;
    size_t count;
    size_t feature_bytes;

    if (!mat_has_valid_shape(out) || !mat_has_valid_shape(x) || gamma == NULL || beta == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (out.rows != x.rows || out.cols != x.cols || mat_ranges_overlap(out, x)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    feature_bytes = (size_t)x.cols * sizeof(f32);
    if (memory_ranges_overlap(out.data, mat_count(out) * sizeof(f32),
                              gamma, feature_bytes) ||
        memory_ranges_overlap(out.data, mat_count(out) * sizeof(f32),
                              beta, feature_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!isfinite((double)epsilon) || !(epsilon > 0.0f)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    count = mat_count(x);
    if (!all_finite_f32(x.data, count) ||
        !all_finite_f32(gamma, (size_t)x.cols) ||
        !all_finite_f32(beta, (size_t)x.cols)) {
        return ML_STATUS_INVALID_STATE;
    }

    staged = (f32*)malloc(count * sizeof(f32));
    if (staged == NULL) return ML_STATUS_ERROR;
    {
        for (r = 0; r < x.rows; ++r) {
            const f32* row_in = &x.data[(size_t)r * (size_t)x.cols];
            f32* row_out = &staged[(size_t)r * (size_t)out.cols];
            double mean;
            double var;
            double rstd;
            double sum = 0.0;

            for (c = 0; c < x.cols; ++c) {
                sum += (double)row_in[c];
            }
            mean = sum / (double)x.cols;

            sum = 0.0;
            for (c = 0; c < x.cols; ++c) {
                const double d = (double)row_in[c] - mean;

                sum += d * d;
            }
            var = sum / (double)x.cols;
            rstd = 1.0 / sqrt(var + (double)epsilon);

            if (!isfinite(mean) || !isfinite(var) || !isfinite(rstd)) {
                free(staged);
                return ML_STATUS_INVALID_STATE;
            }

            for (c = 0; c < x.cols; ++c) {
                const double normalized = ((double)row_in[c] - mean) * rstd;
                const double result =
                    normalized * (double)gamma[c] + (double)beta[c];

                if (!isfinite(result) || result > (double)FLT_MAX || result < -(double)FLT_MAX) {
                    free(staged);
                return ML_STATUS_INVALID_STATE;
                }

                {
                    row_out[c] = (f32)result;
                }
            }
        }
    }

    memcpy(out.data, staged, count * sizeof(f32));
    free(staged);
    return ML_STATUS_OK;
}

ml_status mat_layernorm_rowwise_backward(mat_t dx,
                                         f32* dgamma,
                                         f32* dbeta,
                                         mat_t x,
                                         const f32* gamma,
                                         mat_t dy,
                                         f32 epsilon) {
    int r;
    int c;
    f32* staged;
    double* scratch;
    double* xhat;
    double* dxhat;
    double* dgamma_acc;
    double* dbeta_acc;
    size_t scratch_count;
    size_t feature_bytes;
    size_t matrix_bytes;

    if (!mat_has_valid_shape(dx) || !mat_has_valid_shape(x) || !mat_has_valid_shape(dy) ||
        dgamma == NULL || dbeta == NULL || gamma == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (dx.rows != x.rows || dx.cols != x.cols || dy.rows != x.rows || dy.cols != x.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    feature_bytes = (size_t)x.cols * sizeof(f32);
    matrix_bytes = mat_count(x) * sizeof(f32);
    if (mat_ranges_overlap(dx, x) || mat_ranges_overlap(dx, dy) ||
        memory_ranges_overlap(dx.data, matrix_bytes, gamma, feature_bytes) ||
        memory_ranges_overlap(dx.data, matrix_bytes, dgamma, feature_bytes) ||
        memory_ranges_overlap(dx.data, matrix_bytes, dbeta, feature_bytes) ||
        memory_ranges_overlap(dgamma, feature_bytes, dbeta, feature_bytes) ||
        memory_ranges_overlap(dgamma, feature_bytes, gamma, feature_bytes) ||
        memory_ranges_overlap(dbeta, feature_bytes, gamma, feature_bytes) ||
        memory_ranges_overlap(dgamma, feature_bytes, x.data, matrix_bytes) ||
        memory_ranges_overlap(dgamma, feature_bytes, dy.data, matrix_bytes) ||
        memory_ranges_overlap(dbeta, feature_bytes, x.data, matrix_bytes) ||
        memory_ranges_overlap(dbeta, feature_bytes, dy.data, matrix_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!isfinite((double)epsilon) || !(epsilon > 0.0f)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(x.data, mat_count(x)) ||
        !all_finite_f32(dy.data, mat_count(dy)) ||
        !all_finite_f32(gamma, (size_t)x.cols)) {
        return ML_STATUS_INVALID_STATE;
    }

    if ((size_t)x.cols > ((size_t)-1) / (4u * sizeof(double))) {
        return ML_STATUS_ERROR;
    }

    scratch_count = (size_t)x.cols * 4u;
    scratch = (double*)calloc(scratch_count, sizeof(double));
    if (scratch == NULL) {
        return ML_STATUS_ERROR;
    }

    xhat = scratch;
    dxhat = xhat + x.cols;
    dgamma_acc = dxhat + x.cols;
    dbeta_acc = dgamma_acc + x.cols;

    staged = (f32*)malloc(matrix_bytes);
    if (staged == NULL) { free(scratch); return ML_STATUS_ERROR; }
    {
        memset(dgamma_acc, 0, (size_t)x.cols * 2u * sizeof(double));

        for (r = 0; r < x.rows; ++r) {
            const f32* row_x = &x.data[(size_t)r * (size_t)x.cols];
            const f32* row_dy = &dy.data[(size_t)r * (size_t)dy.cols];
            f32* row_dx = &staged[(size_t)r * (size_t)dx.cols];
            double mean;
            double var;
            double rstd;
            double sum = 0.0;
            double mean_dxhat;
            double mean_dxhat_xhat;

            for (c = 0; c < x.cols; ++c) {
                sum += (double)row_x[c];
            }
            mean = sum / (double)x.cols;

            sum = 0.0;
            for (c = 0; c < x.cols; ++c) {
                const double d = (double)row_x[c] - mean;

                sum += d * d;
            }
            var = sum / (double)x.cols;
            rstd = 1.0 / sqrt(var + (double)epsilon);

            if (!isfinite(mean) || !isfinite(var) || !isfinite(rstd)) {
                free(scratch);
                free(staged);
                return ML_STATUS_INVALID_STATE;
            }

            sum = 0.0;
            for (c = 0; c < x.cols; ++c) {
                xhat[c] = ((double)row_x[c] - mean) * rstd;
                dxhat[c] = (double)row_dy[c] * (double)gamma[c];

                dgamma_acc[c] += (double)row_dy[c] * xhat[c];
                dbeta_acc[c] += (double)row_dy[c];
                sum += dxhat[c];
            }
            mean_dxhat = sum / (double)x.cols;

            sum = 0.0;
            for (c = 0; c < x.cols; ++c) {
                sum += dxhat[c] * xhat[c];
            }
            mean_dxhat_xhat = sum / (double)x.cols;

            if (!isfinite(mean_dxhat) || !isfinite(mean_dxhat_xhat)) {
                free(scratch);
                free(staged);
                return ML_STATUS_INVALID_STATE;
            }

            for (c = 0; c < x.cols; ++c) {
                const double result =
                    rstd * (dxhat[c] - mean_dxhat - xhat[c] * mean_dxhat_xhat);

                if (!isfinite(result) || result > (double)FLT_MAX || result < -(double)FLT_MAX) {
                    free(scratch);
                    free(staged);
                    return ML_STATUS_INVALID_STATE;
                }

                {
                    row_dx[c] = (f32)result;
                }
            }
        }

        for (c = 0; c < x.cols; ++c) {
            if (!isfinite(dgamma_acc[c]) || !isfinite(dbeta_acc[c]) ||
                dgamma_acc[c] > (double)FLT_MAX || dgamma_acc[c] < -(double)FLT_MAX ||
                dbeta_acc[c] > (double)FLT_MAX || dbeta_acc[c] < -(double)FLT_MAX) {
                free(scratch);
                free(staged);
                return ML_STATUS_INVALID_STATE;
            }


        }
    }

    memcpy(dx.data, staged, matrix_bytes);
    for (c = 0; c < x.cols; ++c) {
        dgamma[c] = (f32)dgamma_acc[c]; dbeta[c] = (f32)dbeta_acc[c];
    }
    free(staged);
    free(scratch);

    return ML_STATUS_OK;
}

/*
 * Shared by mat_causal_self_attention and its backward pass (which
 * recomputes the attention weights from q/k rather than requiring the
 * forward call to cache them, mirroring the recompute-not-cache choice
 * already made for mat_layernorm_rowwise_backward's mu/rstd).
 *
 * attn must be pre-allocated seq_len x seq_len (seq_len = q.rows = k.rows).
 * q.cols must equal k.cols (d_head). No shape validation here -- callers
 * validate before calling this internal helper.
 */
static ml_status compute_causal_attention_weights(mat_t attn, mat_t q, mat_t k) {
    const int seq_len = q.rows;
    const int d_head = q.cols;
    const double scale = 1.0 / sqrt((double)d_head);
    int i;
    int j;
    int c;

    for (i = 0; i < seq_len; ++i) {
        f32* attn_row = &attn.data[(size_t)i * (size_t)attn.cols];

        for (j = 0; j < seq_len; ++j) {
            if (j > i) {
                attn_row[j] = -INFINITY;
                continue;
            }

            {
                double sum = 0.0;
                double score;

                for (c = 0; c < d_head; ++c) {
                    const f32 qv = q.data[(size_t)i * (size_t)d_head + (size_t)c];
                    const f32 kv = k.data[(size_t)j * (size_t)d_head + (size_t)c];

                    sum += (double)qv * (double)kv;
                }

                score = sum * scale;
                if (!isfinite(score) || score > (double)FLT_MAX || score < -(double)FLT_MAX) {
                    return ML_STATUS_INVALID_STATE;
                }
                attn_row[j] = (f32)score;
            }
        }
    }

    return mat_softmax_rowwise_inplace(attn);
}

void mat_attention_workspace_free(mat_attention_workspace* ws) {
    if (ws == NULL) return;
    mat_free(&ws->attn); mat_free(&ws->d_attn); mat_free(&ws->d_scores);
    mat_free(&ws->dq); mat_free(&ws->dk); mat_free(&ws->dv);
    memset(ws, 0, sizeof(*ws));
}

ml_status mat_attention_workspace_init(mat_attention_workspace* ws, int n, int d, int v) {
    if (ws == NULL) return ML_STATUS_INVALID_ARGUMENT;
    memset(ws, 0, sizeof(*ws));
    if (n <= 0 || d <= 0 || v <= 0) return ML_STATUS_INVALID_ARGUMENT;
    ws->attn = mat_alloc(n, n); ws->d_attn = mat_alloc(n, n); ws->d_scores = mat_alloc(n, n);
    ws->dq = mat_alloc(n, d); ws->dk = mat_alloc(n, d); ws->dv = mat_alloc(n, v);
    if (!ws->attn.data || !ws->d_attn.data || !ws->d_scores.data || !ws->dq.data || !ws->dk.data || !ws->dv.data) {
        mat_attention_workspace_free(ws); return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static int attention_workspace_valid(const mat_attention_workspace* ws, mat_t q, mat_t v,
                                      const mat_t* external, size_t count) {
    mat_t buffers[6];
    size_t i, j;
    if (ws == NULL) return 0;
    buffers[0] = ws->attn; buffers[1] = ws->d_attn; buffers[2] = ws->d_scores;
    buffers[3] = ws->dq; buffers[4] = ws->dk; buffers[5] = ws->dv;
    for (i = 0; i < 6; ++i) {
        int cols = i < 3 ? q.rows : i < 5 ? q.cols : v.cols;
        if (!mat_has_valid_shape(buffers[i]) || buffers[i].rows != q.rows || buffers[i].cols != cols ||
            memory_ranges_overlap(buffers[i].data, mat_count(buffers[i]) * sizeof(f32), ws, sizeof(*ws))) return 0;
        for (j = 0; j < i; ++j) if (mat_ranges_overlap(buffers[i], buffers[j])) return 0;
        for (j = 0; j < count; ++j) if (mat_ranges_overlap(buffers[i], external[j])) return 0;
    }
    for (j = 0; j < count; ++j)
        if (memory_ranges_overlap(external[j].data, mat_count(external[j]) * sizeof(f32), ws, sizeof(*ws))) return 0;
    return 1;
}

/* Transposed products without allocating materialized transposes. Output is
 * workspace-private, so a numeric failure cannot partially commit user data. */
static ml_status attention_product(mat_t out, mat_t a, mat_t b, int ta, int tb) {
    int r, c, k;
    int inner = ta ? a.rows : a.cols;
    for (r = 0; r < out.rows; ++r) for (c = 0; c < out.cols; ++c) {
        double sum = 0;
        for (k = 0; k < inner; ++k) {
            f32 av = ta ? a.data[(size_t)k * a.cols + r] : a.data[(size_t)r * a.cols + k];
            f32 bv = tb ? b.data[(size_t)c * b.cols + k] : b.data[(size_t)k * b.cols + c];
            sum += (double)av * bv;
        }
        if (!isfinite(sum) || fabs(sum) > FLT_MAX) return ML_STATUS_INVALID_STATE;
        out.data[(size_t)r * out.cols + c] = (f32)sum;
    }
    return ML_STATUS_OK;
}

ml_status mat_causal_self_attention_with_workspace(mat_t out, mat_t q, mat_t k, mat_t v, mat_attention_workspace* ws) {
    mat_t external[] = {out, q, k, v};
    ml_status status;

    if (!mat_has_valid_shape(out) || !mat_has_valid_shape(q) || !mat_has_valid_shape(k) ||
        !mat_has_valid_shape(v)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (q.rows != k.rows || q.rows != v.rows || q.rows != out.rows) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (q.cols != k.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (v.cols != out.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (mat_ranges_overlap(out, q) || mat_ranges_overlap(out, k) ||
        mat_ranges_overlap(out, v)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(q.data, mat_count(q)) ||
        !all_finite_f32(k.data, mat_count(k)) ||
        !all_finite_f32(v.data, mat_count(v))) {
        return ML_STATUS_INVALID_STATE;
    }

    if (!attention_workspace_valid(ws, q, v, external, 4)) return ML_STATUS_INVALID_ARGUMENT;
    ws->cache_valid = 0;
    status = compute_causal_attention_weights(ws->attn, q, k);
    if (status == ML_STATUS_OK) status = mat_matmul(out, ws->attn, v);
    if (status == ML_STATUS_OK) {
        ws->cached_q = q.data; ws->cached_k = k.data; ws->cache_valid = 1;
    }
    return status;
}

ml_status mat_causal_self_attention_backward_with_workspace(mat_t dq, mat_t dk, mat_t dv,
                                             mat_t q, mat_t k, mat_t v,
                                             mat_t dout, mat_attention_workspace* ws, int reuse_cached) {
    mat_t external[] = {dq, dk, dv, q, k, v, dout};
    ml_status status;
    if (!mat_has_valid_shape(dq) || !mat_has_valid_shape(dk) || !mat_has_valid_shape(dv) ||
        !mat_has_valid_shape(q) || !mat_has_valid_shape(k) || !mat_has_valid_shape(v) ||
        !mat_has_valid_shape(dout)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (q.rows != k.rows || q.rows != v.rows) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (q.cols != k.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (dq.rows != q.rows || dq.cols != q.cols || dk.rows != k.rows || dk.cols != k.cols ||
        dv.rows != v.rows || dv.cols != v.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (dout.rows != q.rows || dout.cols != v.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (mat_ranges_overlap(dq, dk) || mat_ranges_overlap(dq, dv) ||
        mat_ranges_overlap(dk, dv) ||
        mat_ranges_overlap(dq, q) || mat_ranges_overlap(dq, k) ||
        mat_ranges_overlap(dq, v) || mat_ranges_overlap(dq, dout) ||
        mat_ranges_overlap(dk, q) || mat_ranges_overlap(dk, k) ||
        mat_ranges_overlap(dk, v) || mat_ranges_overlap(dk, dout) ||
        mat_ranges_overlap(dv, q) || mat_ranges_overlap(dv, k) ||
        mat_ranges_overlap(dv, v) || mat_ranges_overlap(dv, dout)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!all_finite_f32(q.data, mat_count(q)) ||
        !all_finite_f32(k.data, mat_count(k)) ||
        !all_finite_f32(v.data, mat_count(v)) ||
        !all_finite_f32(dout.data, mat_count(dout))) {
        return ML_STATUS_INVALID_STATE;
    }

    if (!attention_workspace_valid(ws, q, v, external, 7) || (reuse_cached != 0 && reuse_cached != 1)) return ML_STATUS_INVALID_ARGUMENT;
    if (reuse_cached && (!ws->cache_valid || ws->cached_q != q.data || ws->cached_k != k.data)) return ML_STATUS_INVALID_STATE;
    status = reuse_cached ? ML_STATUS_OK : compute_causal_attention_weights(ws->attn, q, k);
    if (!reuse_cached) ws->cache_valid = 0;
    if (status == ML_STATUS_OK) status = attention_product(ws->d_attn, dout, v, 0, 1);
    if (status == ML_STATUS_OK) status = mat_softmax_rowwise_backward(ws->d_scores, ws->attn, ws->d_attn);
    if (status == ML_STATUS_OK) status = mat_scale_inplace(ws->d_scores, (f32)(1.0 / sqrt((double)q.cols)));
    if (status == ML_STATUS_OK) status = attention_product(ws->dq, ws->d_scores, k, 0, 0);
    if (status == ML_STATUS_OK) status = attention_product(ws->dk, ws->d_scores, q, 1, 0);
    if (status == ML_STATUS_OK) status = attention_product(ws->dv, ws->attn, dout, 1, 0);
    if (status == ML_STATUS_OK) {
        memcpy(dq.data, ws->dq.data, mat_count(dq) * sizeof(f32));
        memcpy(dk.data, ws->dk.data, mat_count(dk) * sizeof(f32));
        memcpy(dv.data, ws->dv.data, mat_count(dv) * sizeof(f32));
    }
    return status;
}

/* Convenience wrappers preserve the original allocation-owning API. */
ml_status mat_causal_self_attention(mat_t out, mat_t q, mat_t k, mat_t v) {
    mat_t attn;
    ml_status status;
    if (!mat_has_valid_shape(q) || !mat_has_valid_shape(k) || !mat_has_valid_shape(v) || !mat_has_valid_shape(out) ||
        q.rows != k.rows || q.rows != v.rows || q.rows != out.rows || q.cols != k.cols || v.cols != out.cols ||
        mat_ranges_overlap(out, q) || mat_ranges_overlap(out, k) || mat_ranges_overlap(out, v))
        return ML_STATUS_INVALID_ARGUMENT;
    if (!all_finite_f32(q.data, mat_count(q)) || !all_finite_f32(k.data, mat_count(k)) ||
        !all_finite_f32(v.data, mat_count(v))) return ML_STATUS_INVALID_STATE;
    /* The one-shot forward path only needs probabilities, not backward buffers. */
    attn = mat_alloc(q.rows, q.rows);
    if (attn.data == NULL) return ML_STATUS_ERROR;
    status = compute_causal_attention_weights(attn, q, k);
    if (status == ML_STATUS_OK) status = mat_matmul(out, attn, v);
    mat_free(&attn);
    return status;
}

ml_status mat_causal_self_attention_backward(mat_t dq, mat_t dk, mat_t dv, mat_t q, mat_t k, mat_t v, mat_t dout) {
    mat_attention_workspace ws;
    ml_status status;
    if (!mat_has_valid_shape(q) || !mat_has_valid_shape(k) || !mat_has_valid_shape(v) || !mat_has_valid_shape(dout) ||
        !mat_has_valid_shape(dq) || !mat_has_valid_shape(dk) || !mat_has_valid_shape(dv) ||
        q.rows != k.rows || q.rows != v.rows || q.cols != k.cols || dout.rows != q.rows || dout.cols != v.cols ||
        dq.rows != q.rows || dq.cols != q.cols || dk.rows != k.rows || dk.cols != k.cols || dv.rows != v.rows || dv.cols != v.cols)
        return ML_STATUS_INVALID_ARGUMENT;
    status = mat_attention_workspace_init(&ws, q.rows, q.cols, v.cols);
    if (status != ML_STATUS_OK) return status;
    status = mat_causal_self_attention_backward_with_workspace(dq, dk, dv, q, k, v, dout, &ws, 0);
    mat_attention_workspace_free(&ws);
    return status;
}

stats_t stats_f32(const f32* x, size_t n) {
    stats_t s;
    size_t i;
    double sum;

    s.min = 0.0;
    s.max = 0.0;
    s.mean = 0.0;

    if (x == NULL || n == 0u) {
        return s;
    }

    s.min = (double)x[0];
    s.max = (double)x[0];
    sum = 0.0;

    for (i = 0; i < n; ++i) {
        const double v = (double)x[i];

        if (v < s.min) {
            s.min = v;
        }

        if (v > s.max) {
            s.max = v;
        }

        sum += v;
    }

    s.mean = sum / (double)n;

    return s;
}

int all_finite_f32(const f32* x, size_t n) {
    size_t i;

    if (x == NULL || n == 0u) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        if (!isfinite((double)x[i])) {
            return 0;
        }
    }

    return 1;
}
