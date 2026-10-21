#include <string.h>
#include <stddef.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

#include "top_matrix.h"

static int top_matrix_memory_ranges_overlap(const void* a, size_t a_bytes,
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

static int top_matrix_compute_element_count(size_t rows, size_t cols, size_t* out_count) {
    if (out_count == NULL) {
        return 0;
    }

    if (rows == 0 || cols == 0) {
        return 0;
    }

    if (rows > SIZE_MAX / cols) {
        return 0;
    }

    *out_count = rows * cols;
    return 1;
}

static int top_matrix_offset(const top_matrix* mat, size_t row, size_t col, size_t* out_index) {
    if (mat == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (row >= mat->rows || col >= mat->cols) {
        return 0;
    }

    *out_index = row * mat->cols + col;
    return 1;
}

void top_matrix_set_empty(top_matrix* mat) {
    if (mat == NULL) {
        return;
    }

    mat->rows = 0;
    mat->cols = 0;
    mat->data = NULL;
}

int top_matrix_is_valid(const top_matrix* mat) {
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0 && mat->data == NULL) {
        return 1;
    }

    if (mat->rows > 0 && mat->cols > 0 && mat->data != NULL) {
        if (!top_matrix_compute_element_count(mat->rows, mat->cols,
                                              &element_count) ||
            element_count > SIZE_MAX / sizeof(double)) {
            return 0;
        }

        return !top_matrix_memory_ranges_overlap(mat, sizeof(*mat),
                                                 mat->data,
                                                 element_count * sizeof(double));
    }

    return 0;
}

int top_matrix_create(top_matrix* mat, size_t rows, size_t cols) {
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    top_matrix_set_empty(mat);

    if (rows == 0 && cols == 0) {
        return 1;
    }

    if (rows == 0 || cols == 0) {
        return 0;
    }

    if (!top_matrix_compute_element_count(rows, cols, &element_count)) {
        return 0;
    }

    if (element_count > SIZE_MAX / sizeof(double)) {
        return 0;
    }

    mat->data = (double*)malloc(element_count * sizeof(double));
    if (mat->data == NULL) {
        top_matrix_set_empty(mat);
        return 0;
    }

    mat->rows = rows;
    mat->cols = cols;
    return 1;
}

void top_matrix_destroy(top_matrix* mat) {
    if (mat == NULL) {
        return;
    }

    if (mat->data != NULL) {
        free(mat->data);
    }

    top_matrix_set_empty(mat);
}

int top_matrix_fill(top_matrix* mat, double value) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = value;
    }

    return 1;
}

int top_matrix_set(top_matrix* mat, size_t row, size_t col, double value) {
    size_t index;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_offset(mat, row, col, &index)) {
        return 0;
    }

    mat->data[index] = value;
    return 1;
}

int top_matrix_get(const top_matrix* mat, size_t row, size_t col, double* out_value) {
    size_t index;
    size_t element_count;
    size_t matrix_bytes;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_offset(mat, row, col, &index)) {
        return 0;
    }

    *out_value = mat->data[index];
    return 1;
}

int top_matrix_same_shape(const top_matrix* a, const top_matrix* b) {
    if (a == NULL || b == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(a) || !top_matrix_is_valid(b)) {
        return 0;
    }

    return (a->rows == b->rows) && (a->cols == b->cols);
}

int top_matrix_equal(const top_matrix* a, const top_matrix* b) {
    size_t i;
    size_t element_count;

    if (!top_matrix_same_shape(a, b)) {
        return 0;
    }

    if (a->rows == 0 && a->cols == 0) {
        return 1;
    }

    element_count = a->rows * a->cols;

    for (i = 0; i < element_count; ++i) {
        if (a->data[i] != b->data[i]) {
            return 0;
        }
    }

    return 1;
}

/* mode: 0 disjoint ownership, 1 exact data alias allowed, 2 memmove copy. */
static int top_matrix_binary_storage_safe(const top_matrix* a, const top_matrix* b, int mode) {
    const size_t ab = (a->rows * a->cols) * sizeof(double);
    const size_t bb = (b->rows * b->cols) * sizeof(double);
    if (a == b) return 1;
    if (top_matrix_memory_ranges_overlap(a, sizeof(*a), b, sizeof(*b)) ||
        top_matrix_memory_ranges_overlap(a->data, ab, b, sizeof(*b)) ||
        top_matrix_memory_ranges_overlap(b->data, bb, a, sizeof(*a))) return 0;
    return mode == 2 || (mode == 1 && a->data == b->data) ||
           !top_matrix_memory_ranges_overlap(a->data, ab, b->data, bb);
}

int top_matrix_copy(top_matrix* dst, const top_matrix* src) {
    size_t element_count;

    if (dst == NULL || src == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(dst, src)) {
        return 0;
    }

    if (!top_matrix_binary_storage_safe(dst, src, 2)) return 0;

    if (src->rows == 0 && src->cols == 0) {
        return 1;
    }

    element_count = src->rows * src->cols;

    memmove(dst->data, src->data, element_count * sizeof(double));

    return 1;
}

int top_matrix_clone(top_matrix* dst, const top_matrix* src) {
    size_t dst_bytes;
    size_t src_bytes;

    if (dst == NULL || src == NULL) {
        return 0;
    }

    if (dst == src) {
        return top_matrix_is_valid(src);
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         src, sizeof(*src))) {
        return 0;
    }

    if (!top_matrix_is_valid(dst) || !top_matrix_is_valid(src)) {
        return 0;
    }

    if (dst->data != NULL && src->data != NULL) {
        dst_bytes = dst->rows * dst->cols * sizeof(double);
        src_bytes = src->rows * src->cols * sizeof(double);
        if (top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                             src->data, src_bytes)) {
            return 0;
        }
    }

    top_matrix_destroy(dst);

    if (!top_matrix_create(dst, src->rows, src->cols)) {
        top_matrix_set_empty(dst);
        return 0;
    }

    if (!top_matrix_copy(dst, src)) {
        top_matrix_destroy(dst);
        return 0;
    }

    return 1;
}

int top_matrix_swap(top_matrix* a, top_matrix* b) {
    size_t temp_rows;
    size_t temp_cols;
    double* temp_data;

    if (a == NULL || b == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(a) || !top_matrix_is_valid(b)) {
        return 0;
    }

    if (a == b) {
        return 1;
    }

    if (!top_matrix_binary_storage_safe(a, b, 0)) return 0;

    temp_rows = a->rows;
    temp_cols = a->cols;
    temp_data = a->data;

    a->rows = b->rows;
    a->cols = b->cols;
    a->data = b->data;

    b->rows = temp_rows;
    b->cols = temp_cols;
    b->data = temp_data;

    return 1;
}

int top_matrix_zero(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = 0.0;
    }

    return 1;
}

int top_matrix_scale(top_matrix* mat, double factor) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] *= factor;
    }

    return 1;
}

int top_matrix_add_inplace(top_matrix* mat, const top_matrix* rhs) {
    size_t i;
    size_t element_count;

    if (mat == NULL || rhs == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(mat, rhs) ||
        !top_matrix_binary_storage_safe(mat, rhs, 1)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] += rhs->data[i];
    }

    return 1;
}

int top_matrix_sub_inplace(top_matrix* mat, const top_matrix* rhs) {
    size_t i;
    size_t element_count;

    if (mat == NULL || rhs == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(mat, rhs) ||
        !top_matrix_binary_storage_safe(mat, rhs, 1)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] -= rhs->data[i];
    }

    return 1;
}

int top_matrix_transpose(top_matrix* dst, const top_matrix* src) {
    size_t row;
    size_t col;
    size_t dst_bytes;
    size_t src_bytes;
    double value;

    if (dst == NULL || src == NULL) {
        return 0;
    }

    if (dst == src) {
        return 0;
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         src, sizeof(*src))) {
        return 0;
    }

    if (!top_matrix_is_valid(dst) || !top_matrix_is_valid(src)) {
        return 0;
    }

    if (dst->data != NULL && src->data != NULL) {
        dst_bytes = dst->rows * dst->cols * sizeof(double);
        src_bytes = src->rows * src->cols * sizeof(double);
        if (top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                             src->data, src_bytes)) {
            return 0;
        }
    }

    top_matrix_destroy(dst);

    if (!top_matrix_create(dst, src->cols, src->rows)) {
        top_matrix_set_empty(dst);
        return 0;
    }

    for (row = 0; row < src->rows; ++row) {
        for (col = 0; col < src->cols; ++col) {
            if (!top_matrix_get(src, row, col, &value)) {
                top_matrix_destroy(dst);
                return 0;
            }

            if (!top_matrix_set(dst, col, row, value)) {
                top_matrix_destroy(dst);
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_row_fill(top_matrix* mat, size_t row, double value) {
    size_t col;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_set(mat, row, col, value)) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_col_fill(top_matrix* mat, size_t col, double value) {
    size_t row;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_set(mat, row, col, value)) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_row_sum(const top_matrix* mat, size_t row, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;
    double maximum_value = 0.0;
    double compensation = 0.0;
    double scaled_value;
    double next_sum;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (!isfinite(value)) {
            maximum_value = fabs(value);
            break;
        }
        if (fabs(value) > maximum_value) {
            maximum_value = fabs(value);
        }
    }

    if (!isfinite(maximum_value)) {
        for (col = 0; col < mat->cols; ++col) {
            if (!top_matrix_get(mat, row, col, &value)) {
                return 0;
            }
            accumulator += value;
        }
        *out_value = accumulator;
        return 1;
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }
        scaled_value = value / maximum_value;
        next_sum = accumulator + scaled_value;
        if (fabs(accumulator) >= fabs(scaled_value)) {
            compensation += (accumulator - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + accumulator;
        }
        accumulator = next_sum;
    }

    *out_value = maximum_value * (accumulator + compensation);
    return 1;
}

int top_matrix_col_sum(const top_matrix* mat, size_t col, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;
    double maximum_value = 0.0;
    double compensation = 0.0;
    double scaled_value;
    double next_sum;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (!isfinite(value)) {
            maximum_value = fabs(value);
            break;
        }
        if (fabs(value) > maximum_value) {
            maximum_value = fabs(value);
        }
    }

    if (!isfinite(maximum_value)) {
        for (row = 0; row < mat->rows; ++row) {
            if (!top_matrix_get(mat, row, col, &value)) {
                return 0;
            }
            accumulator += value;
        }
        *out_value = accumulator;
        return 1;
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }
        scaled_value = value / maximum_value;
        next_sum = accumulator + scaled_value;
        if (fabs(accumulator) >= fabs(scaled_value)) {
            compensation += (accumulator - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + accumulator;
        }
        accumulator = next_sum;
    }

    *out_value = maximum_value * (accumulator + compensation);
    return 1;
}

int top_matrix_matvec_mul(top_vector* dst, const top_matrix* mat, const top_vector* vec) {
    size_t row;
    size_t col;
    size_t dst_bytes;
    size_t mat_bytes;
    size_t vec_bytes;
    double accumulator;
    double compensation;
    double maximum_mat_value;
    double maximum_vec_value;
    double mat_value;
    double vec_value;
    double product;
    double scaled_product;
    double next_sum;
    int all_finite;

    if (dst == NULL || mat == NULL || vec == NULL) {
        return 0;
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         vec, sizeof(*vec))) {
        return 0;
    }

    if (!top_vector_is_valid(dst) || !top_matrix_is_valid(mat) ||
        !top_vector_is_valid(vec)) {
        return 0;
    }

    if (mat->cols != vec->length) {
        return 0;
    }

    dst_bytes = dst->length * sizeof(double);
    mat_bytes = mat->rows * mat->cols * sizeof(double);
    vec_bytes = vec->length * sizeof(double);

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         mat->data, mat_bytes) ||
        top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         vec->data, vec_bytes) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         vec, sizeof(*vec)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         mat->data, mat_bytes) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         vec->data, vec_bytes)) {
        return 0;
    }

    top_vector_destroy(dst);

    if (!top_vector_create(dst, mat->rows)) {
        top_vector_set_empty(dst);
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        accumulator = 0.0;
        maximum_mat_value = 0.0;
        maximum_vec_value = 0.0;
        all_finite = 1;

        for (col = 0; col < mat->cols; ++col) {
            if (!top_matrix_get(mat, row, col, &mat_value)) {
                top_vector_destroy(dst);
                return 0;
            }

            if (!top_vector_get(vec, col, &vec_value)) {
                top_vector_destroy(dst);
                return 0;
            }

            if (!isfinite(mat_value) || !isfinite(vec_value)) {
                all_finite = 0;
            } else {
                if (fabs(mat_value) > maximum_mat_value) {
                    maximum_mat_value = fabs(mat_value);
                }
                if (fabs(vec_value) > maximum_vec_value) {
                    maximum_vec_value = fabs(vec_value);
                }
            }

            product = mat_value * vec_value;
            accumulator += product;
        }

        /* Preserve the direct path (and its established rounding) whenever it
         * remains representable. If finite operands overflow an intermediate
         * product or partial sum, recompute the dot product in a normalized
         * domain so later cancellation can still produce a finite result. */
        if (all_finite && !isfinite(accumulator)) {
            double scaled_sum = 0.0;

            compensation = 0.0;
            if (maximum_mat_value == 0.0 || maximum_vec_value == 0.0) {
                accumulator = 0.0;
            } else {
                for (col = 0; col < mat->cols; ++col) {
                    if (!top_matrix_get(mat, row, col, &mat_value) ||
                        !top_vector_get(vec, col, &vec_value)) {
                        top_vector_destroy(dst);
                        return 0;
                    }

                    scaled_product = (mat_value / maximum_mat_value) *
                                     (vec_value / maximum_vec_value);
                    next_sum = scaled_sum + scaled_product;
                    if (fabs(scaled_sum) >= fabs(scaled_product)) {
                        compensation += (scaled_sum - next_sum) + scaled_product;
                    } else {
                        compensation += (scaled_product - next_sum) + scaled_sum;
                    }
                    scaled_sum = next_sum;
                }

                scaled_sum += compensation;
                if (scaled_sum == 0.0) {
                    accumulator = 0.0;
                } else {
                    int mat_exponent;
                    int vec_exponent;
                    int sum_exponent;
                    double mat_fraction = frexp(maximum_mat_value, &mat_exponent);
                    double vec_fraction = frexp(maximum_vec_value, &vec_exponent);
                    double sum_fraction = frexp(scaled_sum, &sum_exponent);

                    accumulator = scalbn(mat_fraction * vec_fraction * sum_fraction,
                                         mat_exponent + vec_exponent + sum_exponent);
                }
            }
        }

        if (!top_vector_set(dst, row, accumulator)) {
            top_vector_destroy(dst);
            return 0;
        }
    }

    return 1;
}

int top_matrix_sum(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;
    double maximum_value = 0.0;
    double compensation = 0.0;
    double scaled_value;
    double next_sum;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        double magnitude = fabs(mat->data[i]);

        if (!isfinite(magnitude)) {
            maximum_value = magnitude;
            break;
        }
        if (magnitude > maximum_value) {
            maximum_value = magnitude;
        }
    }

    if (!isfinite(maximum_value)) {
        for (i = 0; i < element_count; ++i) {
            accumulator += mat->data[i];
        }
        *out_value = accumulator;
        return 1;
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_value = mat->data[i] / maximum_value;
        next_sum = accumulator + scaled_value;
        if (fabs(accumulator) >= fabs(scaled_value)) {
            compensation += (accumulator - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + accumulator;
        }
        accumulator = next_sum;
    }

    *out_value = maximum_value * (accumulator + compensation);
    return 1;
}

int top_matrix_row_max(const top_matrix* mat, size_t row, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double best_value;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (!top_matrix_get(mat, row, 0, &best_value)) {
        return 0;
    }

    for (col = 1; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value > best_value) {
            best_value = value;
        }
    }

    *out_value = best_value;
    return 1;
}

int top_matrix_row_min(const top_matrix* mat, size_t row, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double best_value;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (!top_matrix_get(mat, row, 0, &best_value)) {
        return 0;
    }

    for (col = 1; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value < best_value) {
            best_value = value;
        }
    }

    *out_value = best_value;
    return 1;
}

int top_matrix_col_max(const top_matrix* mat, size_t col, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double best_value;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (!top_matrix_get(mat, 0, col, &best_value)) {
        return 0;
    }

    for (row = 1; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value > best_value) {
            best_value = value;
        }
    }

    *out_value = best_value;
    return 1;
}

int top_matrix_col_min(const top_matrix* mat, size_t col, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double best_value;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (!top_matrix_get(mat, 0, col, &best_value)) {
        return 0;
    }

    for (row = 1; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value < best_value) {
            best_value = value;
        }
    }

    *out_value = best_value;
    return 1;
}

int top_matrix_is_square(const top_matrix* mat) {
    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    return mat->rows == mat->cols;
}

int top_matrix_fill_diagonal(top_matrix* mat, double value) {
    size_t i;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    for (i = 0; i < mat->rows; ++i) {
        if (!top_matrix_set(mat, i, i, value)) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_trace(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;
    double maximum_value = 0.0;
    double compensation = 0.0;
    double scaled_value;
    double next_sum;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    for (i = 0; i < mat->rows; ++i) {
        if (!top_matrix_get(mat, i, i, &value)) {
            return 0;
        }

        if (!isfinite(value)) {
            maximum_value = fabs(value);
            break;
        }
        if (fabs(value) > maximum_value) {
            maximum_value = fabs(value);
        }
    }

    if (!isfinite(maximum_value)) {
        for (i = 0; i < mat->rows; ++i) {
            if (!top_matrix_get(mat, i, i, &value)) {
                return 0;
            }
            accumulator += value;
        }
        *out_value = accumulator;
        return 1;
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < mat->rows; ++i) {
        if (!top_matrix_get(mat, i, i, &value)) {
            return 0;
        }
        scaled_value = value / maximum_value;
        next_sum = accumulator + scaled_value;
        if (fabs(accumulator) >= fabs(scaled_value)) {
            compensation += (accumulator - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + accumulator;
        }
        accumulator = next_sum;
    }

    *out_value = maximum_value * (accumulator + compensation);
    return 1;
}

int top_matrix_identity_inplace(top_matrix* mat) {
    size_t row;
    size_t col;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            if (!top_matrix_set(mat, row, col, (row == col) ? 1.0 : 0.0)) {
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_matmul(top_matrix* dst, const top_matrix* a, const top_matrix* b) {
    size_t row;
    size_t col;
    size_t k;
    size_t dst_bytes;
    size_t a_bytes;
    size_t b_bytes;
    double accumulator;
    double compensation;
    double maximum_a_value;
    double maximum_b_value;
    double a_value;
    double b_value;
    double product;
    double scaled_product;
    double next_sum;
    int all_finite;

    if (dst == NULL || a == NULL || b == NULL) {
        return 0;
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst), a, sizeof(*a)) ||
        top_matrix_memory_ranges_overlap(dst, sizeof(*dst), b, sizeof(*b))) {
        return 0;
    }

    if (!top_matrix_is_valid(dst) || !top_matrix_is_valid(a) ||
        !top_matrix_is_valid(b)) {
        return 0;
    }

    if (a->cols != b->rows) {
        return 0;
    }

    dst_bytes = dst->rows * dst->cols * sizeof(double);
    a_bytes = a->rows * a->cols * sizeof(double);
    b_bytes = b->rows * b->cols * sizeof(double);

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         a->data, a_bytes) ||
        top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         b->data, b_bytes) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         a, sizeof(*a)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         b, sizeof(*b)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         a->data, a_bytes) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         b->data, b_bytes)) {
        return 0;
    }

    top_matrix_destroy(dst);

    if (!top_matrix_create(dst, a->rows, b->cols)) {
        top_matrix_set_empty(dst);
        return 0;
    }

    for (row = 0; row < a->rows; ++row) {
        for (col = 0; col < b->cols; ++col) {
            accumulator = 0.0;
            maximum_a_value = 0.0;
            maximum_b_value = 0.0;
            all_finite = 1;

            for (k = 0; k < a->cols; ++k) {
                if (!top_matrix_get(a, row, k, &a_value)) {
                    top_matrix_destroy(dst);
                    return 0;
                }

                if (!top_matrix_get(b, k, col, &b_value)) {
                    top_matrix_destroy(dst);
                    return 0;
                }

                if (!isfinite(a_value) || !isfinite(b_value)) {
                    all_finite = 0;
                } else {
                    if (fabs(a_value) > maximum_a_value) {
                        maximum_a_value = fabs(a_value);
                    }
                    if (fabs(b_value) > maximum_b_value) {
                        maximum_b_value = fabs(b_value);
                    }
                }

                product = a_value * b_value;
                accumulator += product;
            }

            if (all_finite && !isfinite(accumulator)) {
                double scaled_sum = 0.0;

                compensation = 0.0;
                if (maximum_a_value == 0.0 || maximum_b_value == 0.0) {
                    accumulator = 0.0;
                } else {
                    for (k = 0; k < a->cols; ++k) {
                        if (!top_matrix_get(a, row, k, &a_value) ||
                            !top_matrix_get(b, k, col, &b_value)) {
                            top_matrix_destroy(dst);
                            return 0;
                        }

                        scaled_product = (a_value / maximum_a_value) *
                                         (b_value / maximum_b_value);
                        next_sum = scaled_sum + scaled_product;
                        if (fabs(scaled_sum) >= fabs(scaled_product)) {
                            compensation += (scaled_sum - next_sum) + scaled_product;
                        } else {
                            compensation += (scaled_product - next_sum) + scaled_sum;
                        }
                        scaled_sum = next_sum;
                    }

                    scaled_sum += compensation;
                    if (scaled_sum == 0.0) {
                        accumulator = 0.0;
                    } else {
                        int a_exponent;
                        int b_exponent;
                        int sum_exponent;
                        double a_fraction = frexp(maximum_a_value, &a_exponent);
                        double b_fraction = frexp(maximum_b_value, &b_exponent);
                        double sum_fraction = frexp(scaled_sum, &sum_exponent);

                        accumulator = scalbn(a_fraction * b_fraction * sum_fraction,
                                             a_exponent + b_exponent + sum_exponent);
                    }
                }
            }

            if (!top_matrix_set(dst, row, col, accumulator)) {
                top_matrix_destroy(dst);
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_get_row(top_vector* dst, const top_matrix* mat, size_t row) {
    size_t col;
    size_t dst_bytes;
    size_t mat_bytes;
    double value;

    if (dst == NULL || mat == NULL) {
        return 0;
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         mat, sizeof(*mat))) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    mat_bytes = mat->rows * mat->cols * sizeof(double);
    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         mat->data, mat_bytes)) {
        return 0;
    }

    if (!top_vector_is_valid(dst)) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    dst_bytes = dst->length * sizeof(double);

    if (top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         mat->data, mat_bytes)) {
        return 0;
    }

    top_vector_destroy(dst);

    if (!top_vector_create(dst, mat->cols)) {
        top_vector_set_empty(dst);
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            top_vector_destroy(dst);
            return 0;
        }

        if (!top_vector_set(dst, col, value)) {
            top_vector_destroy(dst);
            return 0;
        }
    }

    return 1;
}

int top_matrix_get_col(top_vector* dst, const top_matrix* mat, size_t col) {
    size_t row;
    size_t dst_bytes;
    size_t mat_bytes;
    double value;

    if (dst == NULL || mat == NULL) {
        return 0;
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         mat, sizeof(*mat))) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    mat_bytes = mat->rows * mat->cols * sizeof(double);
    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         mat->data, mat_bytes)) {
        return 0;
    }

    if (!top_vector_is_valid(dst)) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    dst_bytes = dst->length * sizeof(double);

    if (top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         mat->data, mat_bytes)) {
        return 0;
    }

    top_vector_destroy(dst);

    if (!top_vector_create(dst, mat->rows)) {
        top_vector_set_empty(dst);
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            top_vector_destroy(dst);
            return 0;
        }

        if (!top_vector_set(dst, row, value)) {
            top_vector_destroy(dst);
            return 0;
        }
    }

    return 1;
}

int top_matrix_mean(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double scaled_value;
    double next_sum;
    double sum_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        double magnitude = fabs(mat->data[i]);

        if (!isfinite(magnitude)) {
            maximum_value = magnitude;
            break;
        }
        if (magnitude > maximum_value) {
            maximum_value = magnitude;
        }
    }

    if (!isfinite(maximum_value)) {
        if (!top_matrix_sum(mat, &sum_value)) {
            return 0;
        }
        *out_value = sum_value / (double)element_count;
        return 1;
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_value = mat->data[i] / maximum_value;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    *out_value = maximum_value *
                 ((scaled_sum + compensation) / (double)element_count);
    return 1;
}

int top_matrix_row_mean(const top_matrix* mat, size_t row, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double scaled_value;
    double next_sum;
    double sum_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        double magnitude = fabs(mat->data[row * mat->cols + col]);

        if (!isfinite(magnitude)) {
            maximum_value = magnitude;
            break;
        }
        if (magnitude > maximum_value) {
            maximum_value = magnitude;
        }
    }

    if (!isfinite(maximum_value)) {
        if (!top_matrix_row_sum(mat, row, &sum_value)) {
            return 0;
        }
        *out_value = sum_value / (double)mat->cols;
        return 1;
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        scaled_value = mat->data[row * mat->cols + col] / maximum_value;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    *out_value = maximum_value *
                 ((scaled_sum + compensation) / (double)mat->cols);
    return 1;
}

int top_matrix_col_mean(const top_matrix* mat, size_t col, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double scaled_value;
    double next_sum;
    double sum_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        double magnitude = fabs(mat->data[row * mat->cols + col]);

        if (!isfinite(magnitude)) {
            maximum_value = magnitude;
            break;
        }
        if (magnitude > maximum_value) {
            maximum_value = magnitude;
        }
    }

    if (!isfinite(maximum_value)) {
        if (!top_matrix_col_sum(mat, col, &sum_value)) {
            return 0;
        }
        *out_value = sum_value / (double)mat->rows;
        return 1;
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        scaled_value = mat->data[row * mat->cols + col] / maximum_value;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    *out_value = maximum_value *
                 ((scaled_sum + compensation) / (double)mat->rows);
    return 1;
}

int top_matrix_set_row(top_matrix* mat, size_t row, const top_vector* src) {
    size_t col;
    double value;

    if (mat == NULL || src == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat) || !top_vector_is_valid(src)) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (src->length != mat->cols) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_vector_get(src, col, &value)) {
            return 0;
        }

        if (!top_matrix_set(mat, row, col, value)) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_set_col(top_matrix* mat, size_t col, const top_vector* src) {
    size_t row;
    double value;

    if (mat == NULL || src == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat) || !top_vector_is_valid(src)) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (src->length != mat->rows) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_vector_get(src, row, &value)) {
            return 0;
        }

        if (!top_matrix_set(mat, row, col, value)) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_swap_rows(top_matrix* mat, size_t row_a, size_t row_b) {
    size_t col;
    double temp_value;
    double other_value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (row_a >= mat->rows || row_b >= mat->rows) {
        return 0;
    }

    if (row_a == row_b) {
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row_a, col, &temp_value)) {
            return 0;
        }

        if (!top_matrix_get(mat, row_b, col, &other_value)) {
            return 0;
        }

        if (!top_matrix_set(mat, row_a, col, other_value)) {
            return 0;
        }

        if (!top_matrix_set(mat, row_b, col, temp_value)) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_swap_cols(top_matrix* mat, size_t col_a, size_t col_b) {
    size_t row;
    double temp_value;
    double other_value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (col_a >= mat->cols || col_b >= mat->cols) {
        return 0;
    }

    if (col_a == col_b) {
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col_a, &temp_value)) {
            return 0;
        }

        if (!top_matrix_get(mat, row, col_b, &other_value)) {
            return 0;
        }

        if (!top_matrix_set(mat, row, col_a, other_value)) {
            return 0;
        }

        if (!top_matrix_set(mat, row, col_b, temp_value)) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_is_symmetric(const top_matrix* mat) {
    size_t row;
    size_t col;
    double a_value;
    double b_value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = row + 1; col < mat->cols; ++col) {
            if (!top_matrix_get(mat, row, col, &a_value)) {
                return 0;
            }

            if (!top_matrix_get(mat, col, row, &b_value)) {
                return 0;
            }

            if (a_value != b_value) {
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_is_upper_triangular(const top_matrix* mat) {
    size_t row;
    size_t col;
    double value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    for (row = 1; row < mat->rows; ++row) {
        for (col = 0; col < row; ++col) {
            if (!top_matrix_get(mat, row, col, &value)) {
                return 0;
            }

            if (value != 0.0) {
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_is_lower_triangular(const top_matrix* mat) {
    size_t row;
    size_t col;
    double value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = row + 1; col < mat->cols; ++col) {
            if (!top_matrix_get(mat, row, col, &value)) {
                return 0;
            }

            if (value != 0.0) {
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_zero_upper_inplace(top_matrix* mat) {
    size_t row;
    size_t col;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = row + 1; col < mat->cols; ++col) {
            if (!top_matrix_set(mat, row, col, 0.0)) {
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_zero_lower_inplace(top_matrix* mat) {
    size_t row;
    size_t col;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    for (row = 1; row < mat->rows; ++row) {
        for (col = 0; col < row && col < mat->cols; ++col) {
            if (!top_matrix_set(mat, row, col, 0.0)) {
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_get_diagonal(top_vector* dst, const top_matrix* mat) {
    size_t i;
    size_t diagonal_length;
    size_t dst_bytes;
    size_t mat_bytes;
    double value;

    if (dst == NULL || mat == NULL) {
        return 0;
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         mat, sizeof(*mat))) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    mat_bytes = mat->rows * mat->cols * sizeof(double);
    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         mat->data, mat_bytes)) {
        return 0;
    }

    if (!top_vector_is_valid(dst)) {
        return 0;
    }

    diagonal_length = (mat->rows < mat->cols) ? mat->rows : mat->cols;
    dst_bytes = dst->length * sizeof(double);

    if (top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         mat->data, mat_bytes)) {
        return 0;
    }

    top_vector_destroy(dst);

    if (!top_vector_create(dst, diagonal_length)) {
        top_vector_set_empty(dst);
        return 0;
    }

    for (i = 0; i < diagonal_length; ++i) {
        if (!top_matrix_get(mat, i, i, &value)) {
            top_vector_destroy(dst);
            return 0;
        }

        if (!top_vector_set(dst, i, value)) {
            top_vector_destroy(dst);
            return 0;
        }
    }

    return 1;
}

int top_matrix_all_finite(const top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (!isfinite(mat->data[i])) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_sum_squares(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        accumulator += mat->data[i] * mat->data[i];
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_frobenius_norm(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double norm_value = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        norm_value = hypot(norm_value, mat->data[i]);
    }

    *out_value = norm_value;
    return 1;
}

int top_matrix_outer_product(top_matrix* dst, const top_vector* a, const top_vector* b) {
    size_t row;
    size_t col;
    size_t dst_bytes;
    size_t a_bytes;
    size_t b_bytes;
    double a_value;
    double b_value;

    if (dst == NULL || a == NULL || b == NULL) {
        return 0;
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst), a, sizeof(*a)) ||
        top_matrix_memory_ranges_overlap(dst, sizeof(*dst), b, sizeof(*b))) {
        return 0;
    }

    if (!top_vector_is_valid(a) || !top_vector_is_valid(b)) {
        return 0;
    }

    a_bytes = a->length * sizeof(double);
    b_bytes = b->length * sizeof(double);
    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst), a->data, a_bytes) ||
        top_matrix_memory_ranges_overlap(dst, sizeof(*dst), b->data, b_bytes)) {
        return 0;
    }

    if (!top_matrix_is_valid(dst)) {
        return 0;
    }

    dst_bytes = dst->rows * dst->cols * sizeof(double);
    if (top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         a, sizeof(*a)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         b, sizeof(*b)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         a->data, a_bytes) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         b->data, b_bytes)) {
        return 0;
    }

    top_matrix_destroy(dst);

    if (!top_matrix_create(dst, a->length, b->length)) {
        top_matrix_set_empty(dst);
        return 0;
    }

    for (row = 0; row < a->length; ++row) {
        if (!top_vector_get(a, row, &a_value)) {
            top_matrix_destroy(dst);
            return 0;
        }

        for (col = 0; col < b->length; ++col) {
            if (!top_vector_get(b, col, &b_value)) {
                top_matrix_destroy(dst);
                return 0;
            }

            if (!top_matrix_set(dst, row, col, a_value * b_value)) {
                top_matrix_destroy(dst);
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_transpose_inplace_square(top_matrix* mat) {
    size_t row;
    size_t col;
    double a_value;
    double b_value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = row + 1; col < mat->cols; ++col) {
            if (!top_matrix_get(mat, row, col, &a_value)) {
                return 0;
            }

            if (!top_matrix_get(mat, col, row, &b_value)) {
                return 0;
            }

            if (!top_matrix_set(mat, row, col, b_value)) {
                return 0;
            }

            if (!top_matrix_set(mat, col, row, a_value)) {
                return 0;
            }
        }
    }

    return 1;
}

int top_matrix_add_scalar_inplace(top_matrix* mat, double value) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] += value;
    }

    return 1;
}

int top_matrix_sub_scalar_inplace(top_matrix* mat, double value) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] -= value;
    }

    return 1;
}

int top_matrix_clip_min_inplace(top_matrix* mat, double min_value) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] < min_value) {
            mat->data[i] = min_value;
        }
    }

    return 1;
}

int top_matrix_clip_max_inplace(top_matrix* mat, double max_value) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] > max_value) {
            mat->data[i] = max_value;
        }
    }

    return 1;
}

int top_matrix_clip_inplace(top_matrix* mat, double min_value, double max_value) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!(min_value <= max_value)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] < min_value) {
            mat->data[i] = min_value;
        } else if (mat->data[i] > max_value) {
            mat->data[i] = max_value;
        }
    }

    return 1;
}

int top_matrix_row_l2_norm(const top_matrix* mat, size_t row, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double norm_value = 0.0;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    element_count = mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        norm_value = hypot(norm_value, value);
    }

    *out_value = norm_value;
    return 1;
}

int top_matrix_col_l2_norm(const top_matrix* mat, size_t col, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double norm_value = 0.0;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    element_count = mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        norm_value = hypot(norm_value, value);
    }

    *out_value = norm_value;
    return 1;
}

static int top_matrix_row_scaled_sum(const top_matrix* mat, size_t row,
                                     double* out_scale,
                                     double* out_normalized_sum) {
    size_t col;
    size_t offset;
    double scale = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double value;
    double scaled_value;
    double next_sum;

    if (mat == NULL || out_scale == NULL || out_normalized_sum == NULL ||
        !top_matrix_is_valid(mat) || row >= mat->rows) {
        return 0;
    }

    offset = row * mat->cols;
    for (col = 0; col < mat->cols; ++col) {
        value = mat->data[offset + col];
        if (!isfinite(value)) {
            return 0;
        }
        if (fabs(value) > scale) {
            scale = fabs(value);
        }
    }

    if (scale == 0.0) {
        *out_scale = 0.0;
        *out_normalized_sum = 0.0;
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        scaled_value = mat->data[offset + col] / scale;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    *out_scale = scale;
    *out_normalized_sum = scaled_sum + compensation;
    return 1;
}

int top_matrix_normalize_rows_sum_inplace(top_matrix* mat) {
    size_t row;
    size_t col;
    double row_scale;
    double normalized_sum;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_scaled_sum(mat, row, &row_scale,
                                       &normalized_sum)) {
            return 0;
        }

        if (normalized_sum == 0.0) {
            return 0;
        }

        for (col = 0; col < mat->cols; ++col) {
            if (!isfinite((mat->data[row * mat->cols + col] / row_scale) /
                          normalized_sum)) {
                return 0;
            }
        }
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_scaled_sum(mat, row, &row_scale,
                                       &normalized_sum)) {
            return 0;
        }

        for (col = 0; col < mat->cols; ++col) {
            mat->data[row * mat->cols + col] =
                (mat->data[row * mat->cols + col] / row_scale) /
                normalized_sum;
        }
    }

    return 1;
}

static int top_matrix_col_scaled_sum(const top_matrix* mat, size_t col,
                                     double* out_scale,
                                     double* out_normalized_sum) {
    size_t row;
    double scale = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double value;
    double scaled_value;
    double next_sum;

    if (mat == NULL || out_scale == NULL || out_normalized_sum == NULL ||
        !top_matrix_is_valid(mat) || col >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        value = mat->data[row * mat->cols + col];
        if (!isfinite(value)) {
            return 0;
        }
        if (fabs(value) > scale) {
            scale = fabs(value);
        }
    }

    if (scale == 0.0) {
        *out_scale = 0.0;
        *out_normalized_sum = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        scaled_value = mat->data[row * mat->cols + col] / scale;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    *out_scale = scale;
    *out_normalized_sum = scaled_sum + compensation;
    return 1;
}

int top_matrix_normalize_cols_sum_inplace(top_matrix* mat) {
    size_t row;
    size_t col;
    double col_scale;
    double normalized_sum;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_scaled_sum(mat, col, &col_scale,
                                       &normalized_sum)) {
            return 0;
        }

        if (normalized_sum == 0.0) {
            return 0;
        }

        for (row = 0; row < mat->rows; ++row) {
            if (!isfinite((mat->data[row * mat->cols + col] / col_scale) /
                          normalized_sum)) {
                return 0;
            }
        }
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_scaled_sum(mat, col, &col_scale,
                                       &normalized_sum)) {
            return 0;
        }

        for (row = 0; row < mat->rows; ++row) {
            mat->data[row * mat->cols + col] =
                (mat->data[row * mat->cols + col] / col_scale) /
                normalized_sum;
        }
    }

    return 1;
}

int top_matrix_normalize_frobenius_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;
    double scale;
    double scaled_norm = 0.0;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    if (!top_matrix_max_abs(mat, &scale)) {
        return 0;
    }

    if (scale == 0.0) {
        return 0;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        scaled_norm = hypot(scaled_norm, mat->data[i] / scale);
    }

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = (mat->data[i] / scale) / scaled_norm;
    }

    return 1;
}

int top_matrix_max_abs(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double best_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }
    best_value = fabs(mat->data[0]);

    for (i = 1; i < element_count; ++i) {
        if (fabs(mat->data[i]) > best_value) {
            best_value = fabs(mat->data[i]);
        }
    }

    *out_value = best_value;
    return 1;
}

int top_matrix_row_max_abs(const top_matrix* mat, size_t row, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double best_value;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (!top_matrix_get(mat, row, 0, &value)) {
        return 0;
    }

    best_value = fabs(value);

    for (col = 1; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (fabs(value) > best_value) {
            best_value = fabs(value);
        }
    }

    *out_value = best_value;
    return 1;
}

int top_matrix_col_max_abs(const top_matrix* mat, size_t col, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double best_value;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (!top_matrix_get(mat, 0, col, &value)) {
        return 0;
    }

    best_value = fabs(value);

    for (row = 1; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (fabs(value) > best_value) {
            best_value = fabs(value);
        }
    }

    *out_value = best_value;
    return 1;
}

int top_matrix_argmax(const top_matrix* mat, size_t* out_row, size_t* out_col) {
    size_t row;
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    size_t best_row = 0u;
    size_t best_col = 0u;
    double best_value;
    double value;

    if (mat == NULL || out_row == NULL || out_col == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         out_col, sizeof(*out_col))) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (!top_matrix_get(mat, 0, 0, &best_value)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            if (!top_matrix_get(mat, row, col, &value)) {
                return 0;
            }

            if (value > best_value) {
                best_value = value;
                best_row = row;
                best_col = col;
            }
        }
    }

    *out_row = best_row;
    *out_col = best_col;
    return 1;
}

int top_matrix_argmin(const top_matrix* mat, size_t* out_row, size_t* out_col) {
    size_t row;
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    size_t best_row = 0u;
    size_t best_col = 0u;
    double best_value;
    double value;

    if (mat == NULL || out_row == NULL || out_col == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         out_col, sizeof(*out_col))) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (!top_matrix_get(mat, 0, 0, &best_value)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            if (!top_matrix_get(mat, row, col, &value)) {
                return 0;
            }

            if (value < best_value) {
                best_value = value;
                best_row = row;
                best_col = col;
            }
        }
    }

    *out_row = best_row;
    *out_col = best_col;
    return 1;
}

int top_matrix_sum_abs(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        accumulator += fabs(mat->data[i]);
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_mean_abs(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double scaled_value;
    double next_sum;
    double sum_abs_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        double magnitude = fabs(mat->data[i]);

        if (!isfinite(magnitude)) {
            maximum_value = magnitude;
            break;
        }
        if (magnitude > maximum_value) {
            maximum_value = magnitude;
        }
    }

    if (!isfinite(maximum_value)) {
        if (!top_matrix_sum_abs(mat, &sum_abs_value)) {
            return 0;
        }
        *out_value = sum_abs_value / (double)element_count;
        return 1;
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_value = fabs(mat->data[i]) / maximum_value;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= scaled_value) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    *out_value = maximum_value *
                 ((scaled_sum + compensation) / (double)element_count);
    return 1;
}

int top_matrix_max_abs_diff(const top_matrix* a, const top_matrix* b, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double best_value;

    if (a == NULL || b == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(a, b)) {
        return 0;
    }

    element_count = (a->rows == 0 && a->cols == 0) ?
                    0u : a->rows * a->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(a) || !top_matrix_all_finite(b)) {
        return 0;
    }

    if (a->rows == 0 && a->cols == 0) {
        *out_value = 0.0;
        return 1;
    }

    best_value = fabs(a->data[0] - b->data[0]);

    for (i = 1; i < element_count; ++i) {
        double diff_value = fabs(a->data[i] - b->data[i]);

        if (diff_value > best_value) {
            best_value = diff_value;
        }
    }

    *out_value = best_value;
    return 1;
}

int top_matrix_equal_tol(const top_matrix* a, const top_matrix* b, double abs_tol) {
    size_t i;
    size_t element_count;

    if (a == NULL || b == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(a, b)) {
        return 0;
    }

    if (abs_tol < 0.0) {
        return 0;
    }

    if (!top_matrix_all_finite(a) || !top_matrix_all_finite(b)) {
        return 0;
    }

    if (a->rows == 0 && a->cols == 0) {
        return 1;
    }

    element_count = a->rows * a->cols;

    for (i = 0; i < element_count; ++i) {
        if (fabs(a->data[i] - b->data[i]) > abs_tol) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_rmse(const top_matrix* a, const top_matrix* b, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double abs_a;
    double abs_b;
    double diff_scale;
    double scaled_diff;
    double scale_ratio;
    double sum_scale = 0.0;
    double scaled_sum = 0.0;

    if (a == NULL || b == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(a, b)) {
        return 0;
    }

    element_count = (a->rows == 0 && a->cols == 0) ?
                    0u : a->rows * a->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(a) || !top_matrix_all_finite(b)) {
        return 0;
    }

    if (a->rows == 0 && a->cols == 0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        abs_a = fabs(a->data[i]);
        abs_b = fabs(b->data[i]);

        if ((signbit(a->data[i]) != 0) != (signbit(b->data[i]) != 0)) {
            diff_scale = (abs_a > abs_b) ? abs_a : abs_b;
            if (diff_scale == 0.0) {
                continue;
            }
            scaled_diff = (abs_a / diff_scale) + (abs_b / diff_scale);
        } else {
            diff_scale = fabs(a->data[i] - b->data[i]);
            if (diff_scale == 0.0) {
                continue;
            }
            scaled_diff = 1.0;
        }

        if (diff_scale > sum_scale) {
            scale_ratio = sum_scale / diff_scale;
            scaled_sum = scaled_sum * scale_ratio * scale_ratio +
                         scaled_diff * scaled_diff;
            sum_scale = diff_scale;
        } else {
            scale_ratio = diff_scale / sum_scale;
            scaled_sum += scaled_diff * scaled_diff *
                          scale_ratio * scale_ratio;
        }
    }

    *out_value = sum_scale * sqrt(scaled_sum / (double)element_count);
    return 1;
}

int top_matrix_count_nan(const top_matrix* mat, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t element_count;
    size_t matrix_bytes;

    if (mat == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        *out_count = 0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        if (isnan(mat->data[i])) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_matrix_count_inf(const top_matrix* mat, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t element_count;
    size_t matrix_bytes;

    if (mat == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        *out_count = 0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        if (isinf(mat->data[i])) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_matrix_count_nonfinite(const top_matrix* mat, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t element_count;
    size_t matrix_bytes;

    if (mat == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        *out_count = 0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        if (!isfinite(mat->data[i])) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_matrix_replace_nan_inplace(top_matrix* mat, double replacement) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!isfinite(replacement)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (isnan(mat->data[i])) {
            mat->data[i] = replacement;
        }
    }

    return 1;
}

int top_matrix_replace_nonfinite_inplace(top_matrix* mat, double replacement) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!isfinite(replacement)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (!isfinite(mat->data[i])) {
            mat->data[i] = replacement;
        }
    }

    return 1;
}

int top_matrix_negate_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = -mat->data[i];
    }

    return 1;
}

int top_matrix_abs_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = fabs(mat->data[i]);
    }

    return 1;
}

int top_matrix_square_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = mat->data[i] * mat->data[i];
    }

    return 1;
}

int top_matrix_sqrt_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] < 0.0) {
            return 0;
        }
    }

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = sqrt(mat->data[i]);
    }

    return 1;
}

int top_matrix_reciprocal_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] == 0.0) {
            return 0;
        }
    }

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = 1.0 / mat->data[i];
    }

    return 1;
}

int top_matrix_exp_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = exp(mat->data[i]);
    }

    return 1;
}

int top_matrix_log_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] <= 0.0) {
            return 0;
        }
    }

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = log(mat->data[i]);
    }

    return 1;
}

int top_matrix_sigmoid_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;
    double x;
    double z;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        x = mat->data[i];

        if (x >= 0.0) {
            z = exp(-x);
            mat->data[i] = 1.0 / (1.0 + z);
        } else {
            z = exp(x);
            mat->data[i] = z / (1.0 + z);
        }
    }

    return 1;
}

int top_matrix_tanh_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        mat->data[i] = tanh(mat->data[i]);
    }

    return 1;
}

int top_matrix_relu_inplace(top_matrix* mat) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] < 0.0) {
            mat->data[i] = 0.0;
        }
    }

    return 1;
}

int top_matrix_add_row_vector_inplace(top_matrix* mat, const top_vector* row_vec) {
    size_t row;
    size_t col;
    double value;

    if (mat == NULL || row_vec == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat) || !top_vector_is_valid(row_vec)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    if (row_vec->length != mat->cols) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_vector_get(row_vec, col, &value)) {
            return 0;
        }

        for (row = 0; row < mat->rows; ++row) {
            mat->data[row * mat->cols + col] += value;
        }
    }

    return 1;
}

int top_matrix_add_col_vector_inplace(top_matrix* mat, const top_vector* col_vec) {
    size_t row;
    size_t col;
    double value;

    if (mat == NULL || col_vec == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat) || !top_vector_is_valid(col_vec)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    if (col_vec->length != mat->rows) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_vector_get(col_vec, row, &value)) {
            return 0;
        }

        for (col = 0; col < mat->cols; ++col) {
            mat->data[row * mat->cols + col] += value;
        }
    }

    return 1;
}

int top_matrix_row_argmax(const top_matrix* mat, size_t row, size_t* out_col) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    size_t best_col = 0u;
    double best_value;
    double value;

    if (mat == NULL || out_col == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (!top_matrix_get(mat, row, 0, &best_value)) {
        return 0;
    }

    for (col = 1; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value > best_value) {
            best_value = value;
            best_col = col;
        }
    }

    *out_col = best_col;
    return 1;
}

int top_matrix_row_argmin(const top_matrix* mat, size_t row, size_t* out_col) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    size_t best_col = 0u;
    double best_value;
    double value;

    if (mat == NULL || out_col == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (!top_matrix_get(mat, row, 0, &best_value)) {
        return 0;
    }

    for (col = 1; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value < best_value) {
            best_value = value;
            best_col = col;
        }
    }

    *out_col = best_col;
    return 1;
}

int top_matrix_row_softmax_inplace(top_matrix* mat) {
    size_t row;
    size_t col;
    double row_max;
    double value;
    double sum_exp;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    if (mat->cols == 0) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_max(mat, row, &row_max)) {
            return 0;
        }

        sum_exp = 0.0;

        for (col = 0; col < mat->cols; ++col) {
            value = exp(mat->data[row * mat->cols + col] - row_max);
            mat->data[row * mat->cols + col] = value;
            sum_exp += value;
        }

        if (sum_exp == 0.0) {
            return 0;
        }

        for (col = 0; col < mat->cols; ++col) {
            mat->data[row * mat->cols + col] /= sum_exp;
        }
    }

    return 1;
}

int top_matrix_col_argmax(const top_matrix* mat, size_t col, size_t* out_row) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    size_t best_row = 0u;
    double best_value;
    double value;

    if (mat == NULL || out_row == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (!top_matrix_get(mat, 0, col, &best_value)) {
        return 0;
    }

    for (row = 1; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value > best_value) {
            best_value = value;
            best_row = row;
        }
    }

    *out_row = best_row;
    return 1;
}

int top_matrix_col_argmin(const top_matrix* mat, size_t col, size_t* out_row) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    size_t best_row = 0u;
    double best_value;
    double value;

    if (mat == NULL || out_row == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (!top_matrix_get(mat, 0, col, &best_value)) {
        return 0;
    }

    for (row = 1; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value < best_value) {
            best_value = value;
            best_row = row;
        }
    }

    *out_row = best_row;
    return 1;
}

int top_matrix_col_softmax_inplace(top_matrix* mat) {
    size_t row;
    size_t col;
    double col_max;
    double value;
    double sum_exp;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    if (mat->rows == 0) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_max(mat, col, &col_max)) {
            return 0;
        }

        sum_exp = 0.0;

        for (row = 0; row < mat->rows; ++row) {
            value = exp(mat->data[row * mat->cols + col] - col_max);
            mat->data[row * mat->cols + col] = value;
            sum_exp += value;
        }

        if (sum_exp == 0.0) {
            return 0;
        }

        for (row = 0; row < mat->rows; ++row) {
            mat->data[row * mat->cols + col] /= sum_exp;
        }
    }

    return 1;
}

int top_matrix_row_log_softmax_inplace(top_matrix* mat) {
    size_t row;
    size_t col;
    double row_max;
    double sum_exp;
    double log_denom;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    if (mat->cols == 0) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_max(mat, row, &row_max)) {
            return 0;
        }

        sum_exp = 0.0;

        for (col = 0; col < mat->cols; ++col) {
            sum_exp += exp(mat->data[row * mat->cols + col] - row_max);
        }

        if (sum_exp == 0.0) {
            return 0;
        }

        log_denom = row_max + log(sum_exp);

        for (col = 0; col < mat->cols; ++col) {
            mat->data[row * mat->cols + col] -= log_denom;
        }
    }

    return 1;
}

int top_matrix_col_log_softmax_inplace(top_matrix* mat) {
    size_t row;
    size_t col;
    double col_max;
    double sum_exp;
    double log_denom;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    if (mat->rows == 0) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_max(mat, col, &col_max)) {
            return 0;
        }

        sum_exp = 0.0;

        for (row = 0; row < mat->rows; ++row) {
            sum_exp += exp(mat->data[row * mat->cols + col] - col_max);
        }

        if (sum_exp == 0.0) {
            return 0;
        }

        log_denom = col_max + log(sum_exp);

        for (row = 0; row < mat->rows; ++row) {
            mat->data[row * mat->cols + col] -= log_denom;
        }
    }

    return 1;
}

static int top_matrix_row_is_one_hot(const top_matrix* mat, size_t row) {
    size_t col;
    size_t ones_count = 0;
    double value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value == 1.0) {
            ++ones_count;
        } else if (value != 0.0) {
            return 0;
        }
    }

    return ones_count == 1;
}

int top_matrix_row_sum_exp(const top_matrix* mat, size_t row, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        accumulator += exp(value);
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_col_sum_exp(const top_matrix* mat, size_t col, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;
    double value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        accumulator += exp(value);
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_cross_entropy_mean_one_hot(const top_matrix* probs,
                                          const top_matrix* targets,
                                          double* out_value) {
    size_t row;
    size_t col;
    size_t probs_element_count;
    size_t targets_element_count;
    size_t probs_bytes;
    size_t targets_bytes;
    double accumulator = 0.0;
    double prob_value;
    double target_value;

    if (probs == NULL || targets == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(probs) || !top_matrix_is_valid(targets)) {
        return 0;
    }

    probs_element_count = (probs->rows == 0 && probs->cols == 0) ?
                          0u : probs->rows * probs->cols;
    targets_element_count = (targets->rows == 0 && targets->cols == 0) ?
                            0u : targets->rows * targets->cols;
    probs_bytes = probs_element_count * sizeof(double);
    targets_bytes = targets_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         probs, sizeof(*probs)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         probs->data, probs_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         targets, sizeof(*targets)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         targets->data, targets_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(probs, targets)) {
        return 0;
    }

    if (!top_matrix_all_finite(probs) || !top_matrix_all_finite(targets)) {
        return 0;
    }

    if (probs->rows == 0 || probs->cols == 0) {
        return 0;
    }

    for (row = 0; row < probs->rows; ++row) {
        if (!top_matrix_row_is_one_hot(targets, row)) {
            return 0;
        }

        for (col = 0; col < probs->cols; ++col) {
            if (!top_matrix_get(probs, row, col, &prob_value) ||
                !top_matrix_get(targets, row, col, &target_value)) {
                return 0;
            }

            if (prob_value <= 0.0) {
                return 0;
            }

            if (target_value == 1.0) {
                accumulator += -log(prob_value);
            }
        }
    }

    *out_value = accumulator / (double)probs->rows;
    return 1;
}

int top_matrix_nll_mean_one_hot(const top_matrix* log_probs,
                                const top_matrix* targets,
                                double* out_value) {
    size_t row;
    size_t col;
    size_t log_probs_element_count;
    size_t targets_element_count;
    size_t log_probs_bytes;
    size_t targets_bytes;
    double accumulator = 0.0;
    double log_prob_value;
    double target_value;

    if (log_probs == NULL || targets == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(log_probs) || !top_matrix_is_valid(targets)) {
        return 0;
    }

    log_probs_element_count = (log_probs->rows == 0 && log_probs->cols == 0) ?
                              0u : log_probs->rows * log_probs->cols;
    targets_element_count = (targets->rows == 0 && targets->cols == 0) ?
                            0u : targets->rows * targets->cols;
    log_probs_bytes = log_probs_element_count * sizeof(double);
    targets_bytes = targets_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         log_probs, sizeof(*log_probs)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         log_probs->data, log_probs_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         targets, sizeof(*targets)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         targets->data, targets_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(log_probs, targets)) {
        return 0;
    }

    if (!top_matrix_all_finite(log_probs) || !top_matrix_all_finite(targets)) {
        return 0;
    }

    if (log_probs->rows == 0 || log_probs->cols == 0) {
        return 0;
    }

    for (row = 0; row < log_probs->rows; ++row) {
        if (!top_matrix_row_is_one_hot(targets, row)) {
            return 0;
        }

        for (col = 0; col < log_probs->cols; ++col) {
            if (!top_matrix_get(log_probs, row, col, &log_prob_value) ||
                !top_matrix_get(targets, row, col, &target_value)) {
                return 0;
            }

            if (target_value == 1.0) {
                accumulator += -log_prob_value;
            }
        }
    }

    *out_value = accumulator / (double)log_probs->rows;
    return 1;
}

int top_matrix_accuracy_one_hot_argmax(const top_matrix* scores,
                                       const top_matrix* targets,
                                       double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    size_t predicted_col;
    size_t target_col;
    size_t correct_count = 0;

    if (scores == NULL || targets == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(scores, targets)) {
        return 0;
    }

    element_count = (scores->rows == 0 && scores->cols == 0) ?
                    0u : scores->rows * scores->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         scores, sizeof(*scores)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         scores->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         targets, sizeof(*targets)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         targets->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(scores) || !top_matrix_all_finite(targets)) {
        return 0;
    }

    if (scores->rows == 0 || scores->cols == 0) {
        return 0;
    }

    for (row = 0; row < scores->rows; ++row) {
        if (!top_matrix_row_is_one_hot(targets, row)) {
            return 0;
        }

        if (!top_matrix_row_argmax(scores, row, &predicted_col)) {
            return 0;
        }

        if (!top_matrix_row_argmax(targets, row, &target_col)) {
            return 0;
        }

        if (predicted_col == target_col) {
            ++correct_count;
        }
    }

    *out_value = (double)correct_count / (double)scores->rows;
    return 1;
}

int top_matrix_rows_sum_to_value_tol(const top_matrix* mat, double target_value, double abs_tol) {
    size_t row;
    double sum_value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!isfinite(target_value) || !isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_sum(mat, row, &sum_value)) {
            return 0;
        }

        if (fabs(sum_value - target_value) > abs_tol) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_cols_sum_to_value_tol(const top_matrix* mat, double target_value, double abs_tol) {
    size_t col;
    double sum_value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!isfinite(target_value) || !isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_sum(mat, col, &sum_value)) {
            return 0;
        }

        if (fabs(sum_value - target_value) > abs_tol) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_rows_are_probability_distributions(const top_matrix* mat, double abs_tol) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] < 0.0) {
            return 0;
        }
    }

    return top_matrix_rows_sum_to_value_tol(mat, 1.0, abs_tol);
}

int top_matrix_cols_are_probability_distributions(const top_matrix* mat, double abs_tol) {
    size_t i;
    size_t element_count;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    element_count = mat->rows * mat->cols;

    for (i = 0; i < element_count; ++i) {
        if (mat->data[i] < 0.0) {
            return 0;
        }
    }

    return top_matrix_cols_sum_to_value_tol(mat, 1.0, abs_tol);
}

int top_matrix_rows_are_one_hot(const top_matrix* mat) {
    size_t row;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_is_one_hot(mat, row)) {
            return 0;
        }
    }

    return 1;
}

static int top_matrix_col_is_one_hot(const top_matrix* mat, size_t col) {
    size_t row;
    size_t ones_count = 0;
    double value;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value == 1.0) {
            ++ones_count;
        } else if (value != 0.0) {
            return 0;
        }
    }

    return ones_count == 1;
}

int top_matrix_cols_are_one_hot(const top_matrix* mat) {
    size_t col;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_is_one_hot(mat, col)) {
            return 0;
        }
    }

    return 1;
}

int top_matrix_row_entropy(const top_matrix* mat, size_t row, double abs_tol, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double value;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (!top_matrix_rows_are_probability_distributions(mat, abs_tol)) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value > 0.0) {
            accumulator -= value * log(value);
        }
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_col_entropy(const top_matrix* mat, size_t col, double abs_tol, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double value;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (!top_matrix_cols_are_probability_distributions(mat, abs_tol)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value > 0.0) {
            accumulator -= value * log(value);
        }
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_mean_row_entropy(const top_matrix* mat, double abs_tol, double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double entropy_value;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_entropy(mat, row, abs_tol, &entropy_value)) {
            return 0;
        }

        accumulator += entropy_value;
    }

    *out_value = accumulator / (double)mat->rows;
    return 1;
}

int top_matrix_mean_col_entropy(const top_matrix* mat, double abs_tol, double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double entropy_value;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_entropy(mat, col, abs_tol, &entropy_value)) {
            return 0;
        }

        accumulator += entropy_value;
    }

    *out_value = accumulator / (double)mat->cols;
    return 1;
}

static int top_matrix_row_is_probability_distribution_tol(const top_matrix* mat,
                                                          size_t row,
                                                          double abs_tol) {
    size_t col;
    double value;
    double sum_value = 0.0;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (!isfinite(value) || value < 0.0) {
            return 0;
        }

        sum_value += value;
    }

    return fabs(sum_value - 1.0) <= abs_tol;
}

static int top_matrix_col_is_probability_distribution_tol(const top_matrix* mat,
                                                          size_t col,
                                                          double abs_tol) {
    size_t row;
    double value;
    double sum_value = 0.0;

    if (mat == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (!isfinite(value) || value < 0.0) {
            return 0;
        }

        sum_value += value;
    }

    return fabs(sum_value - 1.0) <= abs_tol;
}

int top_matrix_row_cross_entropy(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t row,
                                 double abs_tol,
                                 double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double p_value;
    double q_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    element_count = (p->rows == 0 && p->cols == 0) ?
                    0u : p->rows * p->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    if (row >= p->rows) {
        return 0;
    }

    if (!top_matrix_row_is_probability_distribution_tol(p, row, abs_tol) ||
        !top_matrix_row_is_probability_distribution_tol(q, row, abs_tol)) {
        return 0;
    }

    for (col = 0; col < p->cols; ++col) {
        if (!top_matrix_get(p, row, col, &p_value) ||
            !top_matrix_get(q, row, col, &q_value)) {
            return 0;
        }

        if (p_value > 0.0) {
            if (q_value <= 0.0) {
                return 0;
            }

            accumulator -= p_value * log(q_value);
        }
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_col_cross_entropy(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t col,
                                 double abs_tol,
                                 double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double p_value;
    double q_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    element_count = (p->rows == 0 && p->cols == 0) ?
                    0u : p->rows * p->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    if (col >= p->cols) {
        return 0;
    }

    if (!top_matrix_col_is_probability_distribution_tol(p, col, abs_tol) ||
        !top_matrix_col_is_probability_distribution_tol(q, col, abs_tol)) {
        return 0;
    }

    for (row = 0; row < p->rows; ++row) {
        if (!top_matrix_get(p, row, col, &p_value) ||
            !top_matrix_get(q, row, col, &q_value)) {
            return 0;
        }

        if (p_value > 0.0) {
            if (q_value <= 0.0) {
                return 0;
            }

            accumulator -= p_value * log(q_value);
        }
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_row_kl_divergence(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t row,
                                 double abs_tol,
                                 double* out_value) {
    size_t col;
    size_t p_element_count;
    size_t q_element_count;
    size_t p_bytes;
    size_t q_bytes;
    double p_value;
    double q_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(p) || !top_matrix_is_valid(q)) {
        return 0;
    }

    p_element_count = (p->rows == 0 && p->cols == 0) ?
                      0u : p->rows * p->cols;
    q_element_count = (q->rows == 0 && q->cols == 0) ?
                      0u : q->rows * q->cols;
    p_bytes = p_element_count * sizeof(double);
    q_bytes = q_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, p_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, q_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    if (row >= p->rows) {
        return 0;
    }

    if (!top_matrix_row_is_probability_distribution_tol(p, row, abs_tol) ||
        !top_matrix_row_is_probability_distribution_tol(q, row, abs_tol)) {
        return 0;
    }

    for (col = 0; col < p->cols; ++col) {
        if (!top_matrix_get(p, row, col, &p_value) ||
            !top_matrix_get(q, row, col, &q_value)) {
            return 0;
        }

        if (p_value > 0.0) {
            if (q_value <= 0.0) {
                return 0;
            }

            accumulator += p_value * log(p_value / q_value);
        }
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_col_kl_divergence(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t col,
                                 double abs_tol,
                                 double* out_value) {
    size_t row;
    size_t p_element_count;
    size_t q_element_count;
    size_t p_bytes;
    size_t q_bytes;
    double p_value;
    double q_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(p) || !top_matrix_is_valid(q)) {
        return 0;
    }

    p_element_count = (p->rows == 0 && p->cols == 0) ?
                      0u : p->rows * p->cols;
    q_element_count = (q->rows == 0 && q->cols == 0) ?
                      0u : q->rows * q->cols;
    p_bytes = p_element_count * sizeof(double);
    q_bytes = q_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, p_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, q_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    if (col >= p->cols) {
        return 0;
    }

    if (!top_matrix_col_is_probability_distribution_tol(p, col, abs_tol) ||
        !top_matrix_col_is_probability_distribution_tol(q, col, abs_tol)) {
        return 0;
    }

    for (row = 0; row < p->rows; ++row) {
        if (!top_matrix_get(p, row, col, &p_value) ||
            !top_matrix_get(q, row, col, &q_value)) {
            return 0;
        }

        if (p_value > 0.0) {
            if (q_value <= 0.0) {
                return 0;
            }

            accumulator += p_value * log(p_value / q_value);
        }
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_mean_row_kl_divergence(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value) {
    size_t row;
    size_t p_element_count;
    size_t q_element_count;
    size_t p_bytes;
    size_t q_bytes;
    double row_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(p) || !top_matrix_is_valid(q)) {
        return 0;
    }

    p_element_count = (p->rows == 0 && p->cols == 0) ?
                      0u : p->rows * p->cols;
    q_element_count = (q->rows == 0 && q->cols == 0) ?
                      0u : q->rows * q->cols;
    p_bytes = p_element_count * sizeof(double);
    q_bytes = q_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, p_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, q_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    for (row = 0; row < p->rows; ++row) {
        if (!top_matrix_row_kl_divergence(p, q, row, abs_tol, &row_value)) {
            return 0;
        }

        accumulator += row_value;
    }

    *out_value = accumulator / (double)p->rows;
    return 1;
}

int top_matrix_mean_col_kl_divergence(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value) {
    size_t col;
    size_t p_element_count;
    size_t q_element_count;
    size_t p_bytes;
    size_t q_bytes;
    double col_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(p) || !top_matrix_is_valid(q)) {
        return 0;
    }

    p_element_count = (p->rows == 0 && p->cols == 0) ?
                      0u : p->rows * p->cols;
    q_element_count = (q->rows == 0 && q->cols == 0) ?
                      0u : q->rows * q->cols;
    p_bytes = p_element_count * sizeof(double);
    q_bytes = q_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, p_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, q_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    for (col = 0; col < p->cols; ++col) {
        if (!top_matrix_col_kl_divergence(p, q, col, abs_tol, &col_value)) {
            return 0;
        }

        accumulator += col_value;
    }

    *out_value = accumulator / (double)p->cols;
    return 1;
}

int top_matrix_row_js_divergence(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t row,
                                 double abs_tol,
                                 double* out_value) {
    size_t col;
    size_t p_element_count;
    size_t q_element_count;
    size_t p_bytes;
    size_t q_bytes;
    double p_value;
    double q_value;
    double m_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(p) || !top_matrix_is_valid(q)) {
        return 0;
    }

    p_element_count = (p->rows == 0 && p->cols == 0) ?
                      0u : p->rows * p->cols;
    q_element_count = (q->rows == 0 && q->cols == 0) ?
                      0u : q->rows * q->cols;
    p_bytes = p_element_count * sizeof(double);
    q_bytes = q_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, p_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, q_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    if (row >= p->rows) {
        return 0;
    }

    if (!top_matrix_row_is_probability_distribution_tol(p, row, abs_tol) ||
        !top_matrix_row_is_probability_distribution_tol(q, row, abs_tol)) {
        return 0;
    }

    for (col = 0; col < p->cols; ++col) {
        if (!top_matrix_get(p, row, col, &p_value) ||
            !top_matrix_get(q, row, col, &q_value)) {
            return 0;
        }

        m_value = 0.5 * (p_value + q_value);

        if (p_value > 0.0) {
            accumulator += 0.5 * p_value * log(p_value / m_value);
        }

        if (q_value > 0.0) {
            accumulator += 0.5 * q_value * log(q_value / m_value);
        }
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_col_js_divergence(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t col,
                                 double abs_tol,
                                 double* out_value) {
    size_t row;
    size_t p_element_count;
    size_t q_element_count;
    size_t p_bytes;
    size_t q_bytes;
    double p_value;
    double q_value;
    double m_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(p) || !top_matrix_is_valid(q)) {
        return 0;
    }

    p_element_count = (p->rows == 0 && p->cols == 0) ?
                      0u : p->rows * p->cols;
    q_element_count = (q->rows == 0 && q->cols == 0) ?
                      0u : q->rows * q->cols;
    p_bytes = p_element_count * sizeof(double);
    q_bytes = q_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, p_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, q_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    if (col >= p->cols) {
        return 0;
    }

    if (!top_matrix_col_is_probability_distribution_tol(p, col, abs_tol) ||
        !top_matrix_col_is_probability_distribution_tol(q, col, abs_tol)) {
        return 0;
    }

    for (row = 0; row < p->rows; ++row) {
        if (!top_matrix_get(p, row, col, &p_value) ||
            !top_matrix_get(q, row, col, &q_value)) {
            return 0;
        }

        m_value = 0.5 * (p_value + q_value);

        if (p_value > 0.0) {
            accumulator += 0.5 * p_value * log(p_value / m_value);
        }

        if (q_value > 0.0) {
            accumulator += 0.5 * q_value * log(q_value / m_value);
        }
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_mean_row_js_divergence(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value) {
    size_t row;
    size_t p_element_count;
    size_t q_element_count;
    size_t p_bytes;
    size_t q_bytes;
    double row_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(p) || !top_matrix_is_valid(q)) {
        return 0;
    }

    p_element_count = (p->rows == 0 && p->cols == 0) ?
                      0u : p->rows * p->cols;
    q_element_count = (q->rows == 0 && q->cols == 0) ?
                      0u : q->rows * q->cols;
    p_bytes = p_element_count * sizeof(double);
    q_bytes = q_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, p_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, q_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    for (row = 0; row < p->rows; ++row) {
        if (!top_matrix_row_js_divergence(p, q, row, abs_tol, &row_value)) {
            return 0;
        }

        accumulator += row_value;
    }

    *out_value = accumulator / (double)p->rows;
    return 1;
}

int top_matrix_mean_col_js_divergence(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value) {
    size_t col;
    size_t p_element_count;
    size_t q_element_count;
    size_t p_bytes;
    size_t q_bytes;
    double col_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(p) || !top_matrix_is_valid(q)) {
        return 0;
    }

    p_element_count = (p->rows == 0 && p->cols == 0) ?
                      0u : p->rows * p->cols;
    q_element_count = (q->rows == 0 && q->cols == 0) ?
                      0u : q->rows * q->cols;
    p_bytes = p_element_count * sizeof(double);
    q_bytes = q_element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, p_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, q_bytes)) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    for (col = 0; col < p->cols; ++col) {
        if (!top_matrix_col_js_divergence(p, q, col, abs_tol, &col_value)) {
            return 0;
        }

        accumulator += col_value;
    }

    *out_value = accumulator / (double)p->cols;
    return 1;
}

int top_matrix_mean_row_cross_entropy(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double row_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    element_count = (p->rows == 0 && p->cols == 0) ?
                    0u : p->rows * p->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    for (row = 0; row < p->rows; ++row) {
        if (!top_matrix_row_cross_entropy(p, q, row, abs_tol, &row_value)) {
            return 0;
        }

        accumulator += row_value;
    }

    *out_value = accumulator / (double)p->rows;
    return 1;
}

int top_matrix_mean_col_cross_entropy(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double col_value;
    double accumulator = 0.0;

    if (p == NULL || q == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(p, q)) {
        return 0;
    }

    element_count = (p->rows == 0 && p->cols == 0) ?
                    0u : p->rows * p->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p, sizeof(*p)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         p->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q, sizeof(*q)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         q->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (p->rows == 0 || p->cols == 0) {
        return 0;
    }

    for (col = 0; col < p->cols; ++col) {
        if (!top_matrix_col_cross_entropy(p, q, col, abs_tol, &col_value)) {
            return 0;
        }

        accumulator += col_value;
    }

    *out_value = accumulator / (double)p->cols;
    return 1;
}

int top_matrix_row_perplexity(const top_matrix* mat,
                              size_t row,
                              double abs_tol,
                              double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double entropy_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_row_entropy(mat, row, abs_tol, &entropy_value)) {
        return 0;
    }

    *out_value = exp(entropy_value);
    return 1;
}

int top_matrix_col_perplexity(const top_matrix* mat,
                              size_t col,
                              double abs_tol,
                              double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double entropy_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_col_entropy(mat, col, abs_tol, &entropy_value)) {
        return 0;
    }

    *out_value = exp(entropy_value);
    return 1;
}

int top_matrix_mean_row_perplexity(const top_matrix* mat,
                                   double abs_tol,
                                   double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double row_value;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_perplexity(mat, row, abs_tol, &row_value)) {
            return 0;
        }

        accumulator += row_value;
    }

    *out_value = accumulator / (double)mat->rows;
    return 1;
}

int top_matrix_mean_col_perplexity(const top_matrix* mat,
                                   double abs_tol,
                                   double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double col_value;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_perplexity(mat, col, abs_tol, &col_value)) {
            return 0;
        }

        accumulator += col_value;
    }

    *out_value = accumulator / (double)mat->cols;
    return 1;
}

int top_matrix_row_gini_impurity(const top_matrix* mat,
                                 size_t row,
                                 double abs_tol,
                                 double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double value;
    double sum_squares = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (!top_matrix_row_is_probability_distribution_tol(mat, row, abs_tol)) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        sum_squares += value * value;
    }

    *out_value = 1.0 - sum_squares;
    return 1;
}

int top_matrix_col_gini_impurity(const top_matrix* mat,
                                 size_t col,
                                 double abs_tol,
                                 double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double value;
    double sum_squares = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (!top_matrix_col_is_probability_distribution_tol(mat, col, abs_tol)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        sum_squares += value * value;
    }

    *out_value = 1.0 - sum_squares;
    return 1;
}

int top_matrix_mean_row_gini_impurity(const top_matrix* mat,
                                      double abs_tol,
                                      double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double row_value;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_row_gini_impurity(mat, row, abs_tol, &row_value)) {
            return 0;
        }

        accumulator += row_value;
    }

    *out_value = accumulator / (double)mat->rows;
    return 1;
}

int top_matrix_mean_col_gini_impurity(const top_matrix* mat,
                                      double abs_tol,
                                      double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double col_value;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!isfinite(abs_tol) || abs_tol < 0.0) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_col_gini_impurity(mat, col, abs_tol, &col_value)) {
            return 0;
        }

        accumulator += col_value;
    }

    *out_value = accumulator / (double)mat->cols;
    return 1;
}
int top_matrix_row_one_hot_index(const top_matrix* mat,
                                 size_t row,
                                 size_t* out_col) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double value;

    if (mat == NULL || out_col == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_col, sizeof(*out_col),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    if (!top_matrix_row_is_one_hot(mat, row)) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value == 1.0) {
            *out_col = col;
            return 1;
        }
    }

    return 0;
}

int top_matrix_col_one_hot_index(const top_matrix* mat,
                                 size_t col,
                                 size_t* out_row) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double value;

    if (mat == NULL || out_row == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_row, sizeof(*out_row),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    if (!top_matrix_col_is_one_hot(mat, col)) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (!top_matrix_get(mat, row, col, &value)) {
            return 0;
        }

        if (value == 1.0) {
            *out_row = row;
            return 1;
        }
    }

    return 0;
}

int top_matrix_count_correct_one_hot_argmax(const top_matrix* scores,
                                            const top_matrix* targets,
                                            size_t* out_count) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    size_t predicted_col;
    size_t target_col;
    size_t correct_count = 0;

    if (scores == NULL || targets == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(scores, targets)) {
        return 0;
    }

    element_count = (scores->rows == 0 && scores->cols == 0) ?
                    0u : scores->rows * scores->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         scores, sizeof(*scores)) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         scores->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         targets, sizeof(*targets)) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         targets->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(scores) || !top_matrix_all_finite(targets)) {
        return 0;
    }

    if (scores->rows == 0 || scores->cols == 0) {
        return 0;
    }

    if (!top_matrix_rows_are_one_hot(targets)) {
        return 0;
    }

    for (row = 0; row < scores->rows; ++row) {
        if (!top_matrix_row_argmax(scores, row, &predicted_col)) {
            return 0;
        }

        if (!top_matrix_row_one_hot_index(targets, row, &target_col)) {
            return 0;
        }

        if (predicted_col == target_col) {
            ++correct_count;
        }
    }

    *out_count = correct_count;
    return 1;
}

int top_matrix_count_incorrect_one_hot_argmax(const top_matrix* scores,
                                              const top_matrix* targets,
                                              size_t* out_count) {
    size_t element_count;
    size_t matrix_bytes;
    size_t correct_count;

    if (scores == NULL || targets == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(scores, targets)) {
        return 0;
    }

    element_count = (scores->rows == 0 && scores->cols == 0) ?
                    0u : scores->rows * scores->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         scores, sizeof(*scores)) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         scores->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         targets, sizeof(*targets)) ||
        top_matrix_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         targets->data, matrix_bytes)) {
        return 0;
    }

    if (scores->rows == 0 || scores->cols == 0) {
        return 0;
    }

    if (!top_matrix_count_correct_one_hot_argmax(scores, targets, &correct_count)) {
        return 0;
    }

    *out_count = scores->rows - correct_count;
    return 1;
}

int top_matrix_error_rate_one_hot_argmax(const top_matrix* scores,
                                         const top_matrix* targets,
                                         double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t incorrect_count;

    if (scores == NULL || targets == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_same_shape(scores, targets)) {
        return 0;
    }

    element_count = (scores->rows == 0 && scores->cols == 0) ?
                    0u : scores->rows * scores->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         scores, sizeof(*scores)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         scores->data, matrix_bytes) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         targets, sizeof(*targets)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         targets->data, matrix_bytes)) {
        return 0;
    }

    if (scores->rows == 0 || scores->cols == 0) {
        return 0;
    }

    if (!top_matrix_count_incorrect_one_hot_argmax(scores, targets, &incorrect_count)) {
        return 0;
    }

    *out_value = (double)incorrect_count / (double)scores->rows;
    return 1;
}

int top_matrix_confusion_matrix_one_hot_argmax(top_matrix* dst,
                                               const top_matrix* scores,
                                               const top_matrix* targets) {
    size_t row;
    size_t predicted_col;
    size_t target_col;
    size_t dst_bytes;
    size_t scores_bytes;
    size_t targets_bytes;
    double current_value;

    if (dst == NULL || scores == NULL || targets == NULL) {
        return 0;
    }

    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         scores, sizeof(*scores)) ||
        top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         targets, sizeof(*targets))) {
        return 0;
    }

    if (!top_matrix_same_shape(scores, targets)) {
        return 0;
    }

    scores_bytes = scores->rows * scores->cols * sizeof(double);
    targets_bytes = targets->rows * targets->cols * sizeof(double);
    if (top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         scores->data, scores_bytes) ||
        top_matrix_memory_ranges_overlap(dst, sizeof(*dst),
                                         targets->data, targets_bytes)) {
        return 0;
    }

    if (!top_matrix_is_valid(dst)) {
        return 0;
    }

    dst_bytes = dst->rows * dst->cols * sizeof(double);
    if (top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         scores, sizeof(*scores)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         targets, sizeof(*targets)) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         scores->data, scores_bytes) ||
        top_matrix_memory_ranges_overlap(dst->data, dst_bytes,
                                         targets->data, targets_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(scores) || !top_matrix_all_finite(targets)) {
        return 0;
    }

    if (scores->rows == 0 || scores->cols == 0) {
        return 0;
    }

    if (!top_matrix_rows_are_one_hot(targets)) {
        return 0;
    }

    top_matrix_destroy(dst);

    if (!top_matrix_create(dst, scores->cols, scores->cols)) {
        top_matrix_set_empty(dst);
        return 0;
    }

    if (!top_matrix_zero(dst)) {
        top_matrix_destroy(dst);
        return 0;
    }

    for (row = 0; row < scores->rows; ++row) {
        if (!top_matrix_row_argmax(scores, row, &predicted_col)) {
            top_matrix_destroy(dst);
            return 0;
        }

        if (!top_matrix_row_one_hot_index(targets, row, &target_col)) {
            top_matrix_destroy(dst);
            return 0;
        }

        if (!top_matrix_get(dst, target_col, predicted_col, &current_value)) {
            top_matrix_destroy(dst);
            return 0;
        }

        if (!top_matrix_set(dst, target_col, predicted_col, current_value + 1.0)) {
            top_matrix_destroy(dst);
            return 0;
        }
    }

    return 1;
}

int top_matrix_confusion_trace(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < mat->rows; ++i) {
        accumulator += mat->data[i * mat->cols + i];
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_confusion_total(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 && mat->cols == 0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        accumulator += mat->data[i];
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_confusion_accuracy(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_count = 0.0;
    double scaled_trace = 0.0;
    double scaled_total = 0.0;
    double trace_compensation = 0.0;
    double total_compensation = 0.0;
    double scaled_value;
    double next_sum;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat) || !top_matrix_is_square(mat)) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        const double magnitude = fabs(mat->data[i]);

        if (magnitude > maximum_count) {
            maximum_count = magnitude;
        }
    }

    if (maximum_count == 0.0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_value = mat->data[i] / maximum_count;
        next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;

        if (i / mat->cols == i % mat->cols) {
            next_sum = scaled_trace + scaled_value;
            if (fabs(scaled_trace) >= fabs(scaled_value)) {
                trace_compensation += (scaled_trace - next_sum) + scaled_value;
            } else {
                trace_compensation += (scaled_value - next_sum) + scaled_trace;
            }
            scaled_trace = next_sum;
        }
    }

    scaled_total += total_compensation;
    if (scaled_total <= 0.0) {
        return 0;
    }

    scaled_trace += trace_compensation;
    *out_value = scaled_trace / scaled_total;
    return 1;
}

int top_matrix_confusion_error_rate(const top_matrix* mat, double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double accuracy_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_accuracy(mat, &accuracy_value)) {
        return 0;
    }

    *out_value = 1.0 - accuracy_value;
    return 1;
}

int top_matrix_confusion_row_sum(const top_matrix* mat,
                                 size_t row,
                                 double* out_value) {
    size_t element_count;
    size_t matrix_bytes;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (row >= mat->rows) {
        return 0;
    }

    return top_matrix_row_sum(mat, row, out_value);
}

int top_matrix_confusion_col_sum(const top_matrix* mat,
                                 size_t col,
                                 double* out_value) {
    size_t element_count;
    size_t matrix_bytes;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (col >= mat->cols) {
        return 0;
    }

    return top_matrix_col_sum(mat, col, out_value);
}

int top_matrix_confusion_precision_for_class(const top_matrix* mat,
                                             size_t class_index,
                                             double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_tp;
    double scaled_predicted_count = 0.0;
    double compensation = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (class_index >= mat->rows) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (fabs(mat->data[row * mat->cols + class_index]) > maximum_value) {
            maximum_value = fabs(mat->data[row * mat->cols + class_index]);
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        double scaled_value = mat->data[row * mat->cols + class_index] / maximum_value;
        double next_sum = scaled_predicted_count + scaled_value;
        if (fabs(scaled_predicted_count) >= fabs(scaled_value)) {
            compensation += (scaled_predicted_count - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_predicted_count;
        }
        scaled_predicted_count = next_sum;
    }
    scaled_predicted_count += compensation;
    scaled_tp =
        mat->data[class_index * mat->cols + class_index] / maximum_value;

    if (scaled_predicted_count == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = scaled_tp / scaled_predicted_count;
    return 1;
}

int top_matrix_confusion_recall_for_class(const top_matrix* mat,
                                          size_t class_index,
                                          double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_tp;
    double scaled_actual_count = 0.0;
    double compensation = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (class_index >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        const double absolute_value = fabs(mat->data[class_index * mat->cols + col]);

        if (absolute_value > maximum_value) {
            maximum_value = absolute_value;
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        double scaled_value = mat->data[class_index * mat->cols + col] / maximum_value;
        double next_sum = scaled_actual_count + scaled_value;
        if (fabs(scaled_actual_count) >= fabs(scaled_value)) {
            compensation += (scaled_actual_count - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_actual_count;
        }
        scaled_actual_count = next_sum;
    }
    scaled_actual_count += compensation;

    scaled_tp = mat->data[class_index * mat->cols + class_index] /
                maximum_value;

    if (scaled_actual_count == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = scaled_tp / scaled_actual_count;
    return 1;
}

int top_matrix_confusion_f1_for_class(const top_matrix* mat,
                                      size_t class_index,
                                      double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double precision_value;
    double recall_value;
    double smaller_metric;
    double larger_metric;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_precision_for_class(mat, class_index, &precision_value)) {
        return 0;
    }

    if (!top_matrix_confusion_recall_for_class(mat, class_index, &recall_value)) {
        return 0;
    }

    if (fabs(precision_value) <= fabs(recall_value)) {
        smaller_metric = precision_value;
        larger_metric = recall_value;
    } else {
        smaller_metric = recall_value;
        larger_metric = precision_value;
    }

    if (larger_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    /* 2*a*b/(a+b) = a / (0.5 + 0.5*a/b), with |a| <= |b|.
     * Keep a unscaled: a/b may underflow without erasing a representable
     * final result. Dividing last also avoids premature doubling overflow. */
    denom = 0.5 + 0.5 * (smaller_metric / larger_metric);

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = smaller_metric / denom;
    return 1;
}

int top_matrix_confusion_true_positive_for_class(const top_matrix* mat,
                                                 size_t class_index,
                                                 double* out_value) {
    size_t element_count;
    size_t matrix_bytes;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (class_index >= mat->rows) {
        return 0;
    }

    return top_matrix_get(mat, class_index, class_index, out_value);
}

int top_matrix_confusion_false_positive_for_class(const top_matrix* mat,
                                                  size_t class_index,
                                                  double* out_value) {
    size_t row;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double result_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (class_index >= mat->rows) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        double absolute_value;

        if (row == class_index) {
            continue;
        }

        absolute_value = fabs(mat->data[row * mat->cols + class_index]);
        if (absolute_value > maximum_value) {
            maximum_value = absolute_value;
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        double scaled_value;
        double next_sum;

        if (row == class_index) {
            continue;
        }

        scaled_value = mat->data[row * mat->cols + class_index] / maximum_value;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    result_value = maximum_value * (scaled_sum + compensation);
    if (!isfinite(result_value)) {
        return 0;
    }

    *out_value = result_value;
    return 1;
}

int top_matrix_confusion_false_negative_for_class(const top_matrix* mat,
                                                  size_t class_index,
                                                  double* out_value) {
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double result_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (class_index >= mat->rows) {
        return 0;
    }

    for (col = 0; col < mat->cols; ++col) {
        double absolute_value;

        if (col == class_index) {
            continue;
        }

        absolute_value = fabs(mat->data[class_index * mat->cols + col]);
        if (absolute_value > maximum_value) {
            maximum_value = absolute_value;
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        double scaled_value;
        double next_sum;

        if (col == class_index) {
            continue;
        }

        scaled_value = mat->data[class_index * mat->cols + col] / maximum_value;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    result_value = maximum_value * (scaled_sum + compensation);
    if (!isfinite(result_value)) {
        return 0;
    }

    *out_value = result_value;
    return 1;
}

int top_matrix_confusion_true_negative_for_class(const top_matrix* mat,
                                                 size_t class_index,
                                                 double* out_value) {
    size_t row;
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double result_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (class_index >= mat->rows) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (row == class_index) {
            continue;
        }

        for (col = 0; col < mat->cols; ++col) {
            double absolute_value;

            if (col == class_index) {
                continue;
            }

            absolute_value = fabs(mat->data[row * mat->cols + col]);
            if (absolute_value > maximum_value) {
                maximum_value = absolute_value;
            }
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (row == class_index) {
            continue;
        }

        for (col = 0; col < mat->cols; ++col) {
            double scaled_value;
            double next_sum;

            if (col == class_index) {
                continue;
            }

            scaled_value = mat->data[row * mat->cols + col] / maximum_value;
            next_sum = scaled_sum + scaled_value;
            if (fabs(scaled_sum) >= fabs(scaled_value)) {
                compensation += (scaled_sum - next_sum) + scaled_value;
            } else {
                compensation += (scaled_value - next_sum) + scaled_sum;
            }
            scaled_sum = next_sum;
        }
    }

    result_value = maximum_value * (scaled_sum + compensation);
    if (!isfinite(result_value)) {
        return 0;
    }

    *out_value = result_value;
    return 1;
}

int top_matrix_confusion_specificity_for_class(const top_matrix* mat,
                                               size_t class_index,
                                               double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t row;
    size_t col;
    double maximum_value = 0.0;
    double scaled_tn = 0.0;
    double scaled_total = 0.0;
    double tn_compensation = 0.0;
    double total_compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    /* TN and FP partition all rows except the selected actual class.
     * Scale entries before reducing: either raw count may exceed DBL_MAX.
     * Exclude the unused row so its magnitude cannot erase relevant counts. */
    for (row = 0; row < mat->rows; ++row) {
        if (row == class_index) {
            continue;
        }
        for (col = 0; col < mat->cols; ++col) {
            double magnitude = fabs(mat->data[row * mat->cols + col]);
            if (magnitude > maximum_value) {
                maximum_value = magnitude;
            }
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (row == class_index) {
            continue;
        }
        for (col = 0; col < mat->cols; ++col) {
            double scaled_value = mat->data[row * mat->cols + col] / maximum_value;
            double next_sum = scaled_total + scaled_value;
            if (fabs(scaled_total) >= fabs(scaled_value)) {
                total_compensation += (scaled_total - next_sum) + scaled_value;
            } else {
                total_compensation += (scaled_value - next_sum) + scaled_total;
            }
            scaled_total = next_sum;
            if (col != class_index) {
                next_sum = scaled_tn + scaled_value;
                if (fabs(scaled_tn) >= fabs(scaled_value)) {
                    tn_compensation += (scaled_tn - next_sum) + scaled_value;
                } else {
                    tn_compensation += (scaled_value - next_sum) + scaled_tn;
                }
                scaled_tn = next_sum;
            }
        }
    }
    scaled_tn += tn_compensation;
    /* Reduce TN + FP directly: combining rounded counts can erase a
     * denominator residual even when both count reductions compensate. */
    denom = scaled_total + total_compensation;

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = scaled_tn / denom;
    return 1;
}

int top_matrix_confusion_negative_predictive_value_for_class(const top_matrix* mat,
                                                             size_t class_index,
                                                             double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t row;
    size_t col;
    double maximum_value = 0.0;
    double scaled_tn = 0.0;
    double scaled_total = 0.0;
    double tn_compensation = 0.0;
    double total_compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    /* TN and FN partition all columns except the selected predicted class.
     * Scale relevant entries before summing: raw counts may exceed DBL_MAX.
     * The unused column must not influence the scale. */
    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            double magnitude;
            if (col == class_index) {
                continue;
            }
            magnitude = fabs(mat->data[row * mat->cols + col]);
            if (magnitude > maximum_value) {
                maximum_value = magnitude;
            }
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            double scaled_value;
            double next_sum;
            if (col == class_index) {
                continue;
            }
            scaled_value = mat->data[row * mat->cols + col] / maximum_value;
            next_sum = scaled_total + scaled_value;
            if (fabs(scaled_total) >= fabs(scaled_value)) {
                total_compensation += (scaled_total - next_sum) + scaled_value;
            } else {
                total_compensation += (scaled_value - next_sum) + scaled_total;
            }
            scaled_total = next_sum;
            if (row != class_index) {
                next_sum = scaled_tn + scaled_value;
                if (fabs(scaled_tn) >= fabs(scaled_value)) {
                    tn_compensation += (scaled_tn - next_sum) + scaled_value;
                } else {
                    tn_compensation += (scaled_value - next_sum) + scaled_tn;
                }
                scaled_tn = next_sum;
            }
        }
    }
    scaled_tn += tn_compensation;
    /* Keep denominator residuals independent of rounded TN/FN counts. */
    denom = scaled_total + total_compensation;

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = scaled_tn / denom;
    return 1;
}

int top_matrix_confusion_false_discovery_rate_for_class(const top_matrix* mat,
                                                        size_t class_index,
                                                        double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t row;
    double maximum_value = 0.0;
    double scaled_total = 0.0;
    double total_compensation = 0.0;
    double scaled_fp = 0.0;
    double compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    /* Only the selected predicted-class column contributes to TP and FP.
     * Scale its entries before reduction so an overflowing raw FP is never
     * materialized. Compute FP directly, not as 1 - precision, to retain
     * small false-discovery rates and the zero-denominator convention. */
    for (row = 0; row < mat->rows; ++row) {
        double magnitude = fabs(mat->data[row * mat->cols + class_index]);
        if (magnitude > maximum_value) {
            maximum_value = magnitude;
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        double scaled_value = mat->data[row * mat->cols + class_index] / maximum_value;
        double next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
        if (row != class_index) {
            next_sum = scaled_fp + scaled_value;
            if (fabs(scaled_fp) >= fabs(scaled_value)) {
                compensation += (scaled_fp - next_sum) + scaled_value;
            } else {
                compensation += (scaled_value - next_sum) + scaled_fp;
            }
            scaled_fp = next_sum;
        }
    }
    scaled_fp += compensation;
    /* Keep TP + FP independent of rounding in the FP numerator. */
    denom = scaled_total + total_compensation;

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = scaled_fp / denom;
    return 1;
}

int top_matrix_confusion_false_negative_rate_for_class(const top_matrix* mat,
                                                       size_t class_index,
                                                       double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t col;
    double maximum_value = 0.0;
    double scaled_total = 0.0;
    double total_compensation = 0.0;
    double scaled_fn = 0.0;
    double compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    /* TP and FN partition the selected actual-class row. Scale entries
     * before reducing FN; the raw count need not fit in a double.
     * Direct FN division preserves small rates and zero denominators,
     * unlike subtracting recall from one. */
    for (col = 0; col < mat->cols; ++col) {
        double magnitude = fabs(mat->data[class_index * mat->cols + col]);
        if (magnitude > maximum_value) {
            maximum_value = magnitude;
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (col = 0; col < mat->cols; ++col) {
        double scaled_value = mat->data[class_index * mat->cols + col] / maximum_value;
        double next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
        if (col != class_index) {
            next_sum = scaled_fn + scaled_value;
            if (fabs(scaled_fn) >= fabs(scaled_value)) {
                compensation += (scaled_fn - next_sum) + scaled_value;
            } else {
                compensation += (scaled_value - next_sum) + scaled_fn;
            }
            scaled_fn = next_sum;
        }
    }
    scaled_fn += compensation;
    /* Do not reconstruct the denominator from a rounded FN count. */
    denom = scaled_total + total_compensation;

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = scaled_fn / denom;
    return 1;
}

int top_matrix_confusion_false_positive_rate_for_class(const top_matrix* mat,
                                                       size_t class_index,
                                                       double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t row;
    size_t col;
    double maximum_value = 0.0;
    double scaled_fp = 0.0;
    double scaled_total = 0.0;
    double fp_compensation = 0.0;
    double total_compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    /* FP and TN partition all rows except the selected actual class.
     * Scale relevant entries before reduction; neither raw count needs to
     * fit in a double. Direct FP division avoids cancellation from computing
     * 1 - specificity and preserves the zero-denominator convention. */
    for (row = 0; row < mat->rows; ++row) {
        if (row == class_index) {
            continue;
        }
        for (col = 0; col < mat->cols; ++col) {
            double magnitude = fabs(mat->data[row * mat->cols + col]);
            if (magnitude > maximum_value) {
                maximum_value = magnitude;
            }
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (row = 0; row < mat->rows; ++row) {
        if (row == class_index) {
            continue;
        }
        for (col = 0; col < mat->cols; ++col) {
            double scaled_value = mat->data[row * mat->cols + col] / maximum_value;
            double next_sum = scaled_total + scaled_value;
            if (fabs(scaled_total) >= fabs(scaled_value)) {
                total_compensation += (scaled_total - next_sum) + scaled_value;
            } else {
                total_compensation += (scaled_value - next_sum) + scaled_total;
            }
            scaled_total = next_sum;
            if (col == class_index) {
                next_sum = scaled_fp + scaled_value;
                if (fabs(scaled_fp) >= fabs(scaled_value)) {
                    fp_compensation += (scaled_fp - next_sum) + scaled_value;
                } else {
                    fp_compensation += (scaled_value - next_sum) + scaled_fp;
                }
                scaled_fp = next_sum;
            }
        }
    }
    scaled_fp += fp_compensation;
    /* Reduce FP + TN independently to retain cancellation residuals that
     * would be lost by adding separately rounded counts. */
    denom = scaled_total + total_compensation;

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = scaled_fp / denom;
    return 1;
}

int top_matrix_confusion_balanced_accuracy_for_class(const top_matrix* mat,
                                                     size_t class_index,
                                                     double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double recall_value;
    double specificity_value;
    double metric_sum;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_recall_for_class(mat, class_index, &recall_value)) {
        return 0;
    }

    if (!top_matrix_confusion_specificity_for_class(mat, class_index, &specificity_value)) {
        return 0;
    }

    metric_sum = recall_value + specificity_value;
    if (isfinite(recall_value) && isfinite(specificity_value) && !isfinite(metric_sum)) {
        *out_value = 0.5 * recall_value + 0.5 * specificity_value;
    } else {
        /* Sum first when representable, preserving equal subnormal rates. */
        *out_value = 0.5 * metric_sum;
    }
    return 1;
}

int top_matrix_confusion_macro_precision(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_precision_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_precision_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_macro_recall(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_recall_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_recall_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_macro_f1(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_f1_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_f1_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_micro_precision(const top_matrix* mat,
                                         double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum_tp = 0.0;
    double scaled_total = 0.0;
    double tp_compensation = 0.0;
    double total_compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    /* Summed TP is the diagonal; summed TP + FP is the whole matrix.
     * Reduce scaled entries directly, never forming per-class raw FP. */
    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    for (i = 0; i < element_count; ++i) {
        double scaled_value = mat->data[i] / maximum_value;
        double next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
        if (i / mat->cols == i % mat->cols) {
            next_sum = scaled_sum_tp + scaled_value;
            if (fabs(scaled_sum_tp) >= fabs(scaled_value)) {
                tp_compensation += (scaled_sum_tp - next_sum) + scaled_value;
            } else {
                tp_compensation += (scaled_value - next_sum) + scaled_sum_tp;
            }
            scaled_sum_tp = next_sum;
        }
    }

    scaled_sum_tp += tp_compensation;
    denom = scaled_total + total_compensation;

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = scaled_sum_tp / denom;
    return 1;
}

int top_matrix_confusion_micro_recall(const top_matrix* mat,
                                      double* out_value) {
    /* Over all classes, both summed FN and summed FP contain every
     * off-diagonal entry once. Recall and precision therefore share the
     * diagonal/total ratio and the same validation/zero-denominator contract.
     * Delegate before any writes so output-alias rejection is preserved. */
    return top_matrix_confusion_micro_precision(mat, out_value);
}

int top_matrix_confusion_micro_f1(const top_matrix* mat,
                                  double* out_value) {
    /* For a full multiclass confusion matrix, micro precision == recall.
     * Their harmonic mean is the same diagonal/total ratio, including the
     * zero-denominator convention. Reuse its validation and stable reduction
     * instead of scanning twice and recombining two identical values. */
    return top_matrix_confusion_micro_precision(mat, out_value);
}

int top_matrix_confusion_macro_specificity(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_specificity_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_specificity_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_macro_balanced_accuracy(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_balanced_accuracy_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_balanced_accuracy_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_precision(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double precision_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_precision_for_class(mat, class_index, &precision_value)) {
            return 0;
        }

        if (!isfinite(precision_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && precision_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(precision_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * precision_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && precision_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_precision_for_class(mat, class_index, &precision_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || precision_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(precision_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_weighted_f1(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double f1_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_f1_for_class(mat, class_index, &f1_value)) {
            return 0;
        }

        if (!isfinite(f1_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && f1_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(f1_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * f1_value;
            double next_sum = scaled_weighted_sum + term;
            /* Recompute nonzero subnormal products before their reduced
             * relative precision can contaminate the final quotient. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && f1_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_f1_for_class(mat, class_index, &f1_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || f1_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(f1_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_weighted_recall(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        /* Nonzero row support cancels recall's denominator. Zero-support
         * rows contribute zero by the per-class recall convention. */
        if (normalized_support != 0.0) {
            double term = mat->data[class_index * mat->cols + class_index] / maximum_value;
            double next_sum = scaled_weighted_sum + term;
            if (fabs(scaled_weighted_sum) >= fabs(term)) {
                weighted_compensation += (scaled_weighted_sum - next_sum) + term;
            } else {
                weighted_compensation += (term - next_sum) + scaled_weighted_sum;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_weighted_specificity(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double specificity_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_specificity_for_class(mat, class_index, &specificity_value)) {
            return 0;
        }

        if (!isfinite(specificity_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && specificity_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(specificity_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * specificity_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && specificity_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_specificity_for_class(mat, class_index, &specificity_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || specificity_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(specificity_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_weighted_balanced_accuracy(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double balanced_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_balanced_accuracy_for_class(mat, class_index, &balanced_value)) {
            return 0;
        }

        if (!isfinite(balanced_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && balanced_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(balanced_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * balanced_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && balanced_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_balanced_accuracy_for_class(mat, class_index, &balanced_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || balanced_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(balanced_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_macro_negative_predictive_value(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_negative_predictive_value_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_negative_predictive_value_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_macro_false_positive_rate(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_false_positive_rate_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_false_positive_rate_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_negative_predictive_value(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_negative_predictive_value_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_negative_predictive_value_for_class(mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_weighted_false_positive_rate(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_false_positive_rate_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_false_positive_rate_for_class(mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_weighted_false_negative_rate(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        /* Nonzero row support cancels FNR's denominator. Zero-support
         * rows contribute zero by the per-class convention. Sum off-diagonal
         * entries directly: subtracting recall from one loses tiny FNRs. */
        if (normalized_support != 0.0) {
            size_t col;
            for (col = 0; col < mat->cols; ++col) {
                double term;
                double next_sum;
                if (col == class_index) {
                    continue;
                }
                term = mat->data[class_index * mat->cols + col] / maximum_value;
                next_sum = scaled_weighted_sum + term;
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
                scaled_weighted_sum = next_sum;
            }
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_macro_false_negative_rate(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_false_negative_rate_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_false_negative_rate_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_macro_false_discovery_rate(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_false_discovery_rate_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_false_discovery_rate_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_false_discovery_rate(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_false_discovery_rate_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_false_discovery_rate_for_class(mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_micro_negative_predictive_value(const top_matrix* mat,
                                                         double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum_tn = 0.0;
    double scaled_total = 0.0;
    double tn_compensation = 0.0;
    double total_compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    /* In an n-class matrix, diagonal entries contribute to TN n-1 times,
     * off-diagonal entries n-2 times, and each off-diagonal contributes to FN
     * once. Thus TN + FN = (n-1) * total. The one-class case has no negatives. */
    if (mat->rows == 1) {
        *out_value = 0.0;
        return 1;
    }
    for (i = 0; i < element_count; ++i) {
        maximum_value = fmax(maximum_value, fabs(mat->data[i]));
    }
    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (i = 0; i < element_count; ++i) {
        double scaled_value = mat->data[i] / maximum_value;
        double next_sum = scaled_total + scaled_value;
        double tn_term;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
        tn_term = scaled_value * (double)(i / mat->cols == i % mat->cols ?
                                         mat->rows - 1 : mat->rows - 2);
        next_sum = scaled_sum_tn + tn_term;
        if (fabs(scaled_sum_tn) >= fabs(tn_term)) {
            tn_compensation += (scaled_sum_tn - next_sum) + tn_term;
        } else {
            tn_compensation += (tn_term - next_sum) + scaled_sum_tn;
        }
        scaled_sum_tn = next_sum;
    }
    denom = (scaled_total + total_compensation) * (double)(mat->rows - 1);
    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    *out_value = (scaled_sum_tn + tn_compensation) / denom;
    return 1;
}

int top_matrix_confusion_micro_specificity(const top_matrix* mat,
                                           double* out_value) {
    /* Summed FP and summed FN each include every off-diagonal entry once.
     * Specificity and NPV therefore share the same full-matrix TN ratio,
     * validation, zero-denominator, and single-class conventions. */
    return top_matrix_confusion_micro_negative_predictive_value(mat, out_value);
}

int top_matrix_confusion_micro_false_positive_rate(const top_matrix* mat,
                                                   double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_fp = 0.0;
    double scaled_total = 0.0;
    double fp_compensation = 0.0;
    double total_compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    /* Summed FP is every off-diagonal entry once. Summed TN + FP is
     * (n-1) times the total. Direct reduction avoids raw counts and retains
     * tiny FPR values that would be lost in 1 - specificity. */
    if (mat->rows == 1) {
        *out_value = 0.0;
        return 1;
    }
    for (i = 0; i < element_count; ++i) {
        maximum_value = fmax(maximum_value, fabs(mat->data[i]));
    }
    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (i = 0; i < element_count; ++i) {
        double scaled_value = mat->data[i] / maximum_value;
        double next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
        if (i / mat->cols != i % mat->cols) {
            next_sum = scaled_fp + scaled_value;
            if (fabs(scaled_fp) >= fabs(scaled_value)) {
                fp_compensation += (scaled_fp - next_sum) + scaled_value;
            } else {
                fp_compensation += (scaled_value - next_sum) + scaled_fp;
            }
            scaled_fp = next_sum;
        }
    }
    denom = (scaled_total + total_compensation) * (double)(mat->rows - 1);
    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    *out_value = (scaled_fp + fp_compensation) / denom;
    return 1;
}

int top_matrix_confusion_micro_balanced_accuracy(const top_matrix* mat,
                                                 double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double recall_value;
    double specificity_value;
    double metric_sum;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_micro_recall(mat, &recall_value)) {
        return 0;
    }

    if (!top_matrix_confusion_micro_specificity(mat, &specificity_value)) {
        return 0;
    }

    metric_sum = recall_value + specificity_value;
    if (isfinite(recall_value) && isfinite(specificity_value) && !isfinite(metric_sum)) {
        *out_value = 0.5 * recall_value + 0.5 * specificity_value;
    } else {
        /* Sum first when representable so tiny equal operands are not each
         * rounded to zero by premature halving. */
        *out_value = 0.5 * metric_sum;
    }
    return 1;
}

int top_matrix_confusion_micro_false_negative_rate(const top_matrix* mat,
                                                   double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_fn = 0.0;
    double scaled_total = 0.0;
    double fn_compensation = 0.0;
    double total_compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    /* Summed FN contains every off-diagonal entry once; TP + FN is
     * the total. Reduce entries directly rather than forming raw counts
     * or subtracting recall from one, which would erase tiny rates. */
    for (i = 0; i < element_count; ++i) {
        maximum_value = fmax(maximum_value, fabs(mat->data[i]));
    }
    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (i = 0; i < element_count; ++i) {
        double scaled_value = mat->data[i] / maximum_value;
        double next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
        if (i / mat->cols != i % mat->cols) {
            next_sum = scaled_fn + scaled_value;
            if (fabs(scaled_fn) >= fabs(scaled_value)) {
                fn_compensation += (scaled_fn - next_sum) + scaled_value;
            } else {
                fn_compensation += (scaled_value - next_sum) + scaled_fn;
            }
            scaled_fn = next_sum;
        }
    }
    denom = scaled_total + total_compensation;
    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    *out_value = (scaled_fn + fn_compensation) / denom;
    return 1;
}

int top_matrix_confusion_micro_false_discovery_rate(const top_matrix* mat,
                                                    double* out_value) {
    /* Summed FP and summed FN each contain every off-diagonal entry once.
     * Both micro FDR and FNR are therefore off-diagonal sum / total, with
     * identical validation and zero-denominator conventions. Reuse the direct
     * scaled reduction, not 1 - precision, to preserve tiny rates. */
    return top_matrix_confusion_micro_false_negative_rate(mat, out_value);
}

int top_matrix_confusion_matthews_corrcoef_for_class(const top_matrix* mat,
                                                     size_t class_index,
                                                     double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t i;
    size_t row;
    size_t col;
    /* Buckets: TP, TN, FP, FN, each with an independent entry scale. */
    double bucket_scales[4] = {0.0, 0.0, 0.0, 0.0};
    double counts[4] = {0.0, 0.0, 0.0, 0.0};
    double compensation[4] = {0.0, 0.0, 0.0, 0.0};
    const size_t marginal_left[4] = {0u, 0u, 1u, 1u};
    const size_t marginal_right[4] = {2u, 3u, 2u, 3u};
    double fractions[4];
    int exponents[4];
    double denominator_fraction = 1.0;
    int denominator_exponent = 0;
    double positive_product;
    double negative_product;
    double numerator_fraction;
    int positive_exponent;
    int negative_exponent;
    int numerator_exponent;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            size_t bucket = row == class_index ?
                            (col == class_index ? 0u : 3u) :
                            (col == class_index ? 2u : 1u);
            double magnitude = fabs(mat->data[row * mat->cols + col]);
            if (magnitude > bucket_scales[bucket]) {
                bucket_scales[bucket] = magnitude;
            }
        }
    }

    /* Do not reconstruct raw counts: TN, FP or FN can exceed DBL_MAX
     * even though the dimensionless correlation remains representable. */
    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            size_t bucket = row == class_index ?
                            (col == class_index ? 0u : 3u) :
                            (col == class_index ? 2u : 1u);
            double scaled_value = bucket_scales[bucket] == 0.0 ? 0.0 :
                                  mat->data[row * mat->cols + col] / bucket_scales[bucket];
            double next_sum = counts[bucket] + scaled_value;
            if (fabs(counts[bucket]) >= fabs(scaled_value)) {
                compensation[bucket] += (counts[bucket] - next_sum) + scaled_value;
            } else {
                compensation[bucket] += (scaled_value - next_sum) + counts[bucket];
            }
            counts[bucket] = next_sum;
        }
    }
    for (i = 0; i < 4; ++i) {
        int scale_exponent;
        int sum_exponent;
        int normalized_exponent;
        double scale_fraction = frexp(bucket_scales[i], &scale_exponent);
        double sum_fraction = frexp(counts[i] + compensation[i], &sum_exponent);
        fractions[i] = frexp(scale_fraction * sum_fraction, &normalized_exponent);
        exponents[i] = fractions[i] == 0.0 ? 0 :
                       scale_exponent + sum_exponent + normalized_exponent;
    }
    /* Keep powers of two separate through both products and the division.
     * A nonzero marginal is not a zero denominator just because its product
     * with the other marginals would underflow. */
    for (i = 0; i < 4; ++i) {
        size_t left = marginal_left[i];
        size_t right = marginal_right[i];
        int common_exponent = fractions[left] == 0.0 ? exponents[right] :
                              fractions[right] == 0.0 ? exponents[left] :
                              exponents[left] > exponents[right] ?
                              exponents[left] : exponents[right];
        double factor = scalbn(fractions[left], exponents[left] - common_exponent) +
                        scalbn(fractions[right], exponents[right] - common_exponent);
        int exponent;
        if (factor == 0.0) {
            *out_value = 0.0;
            return 1;
        }
        denominator_fraction *= frexp(factor, &exponent);
        denominator_exponent += common_exponent + exponent;
    }
    if (denominator_exponent % 2 != 0) {
        denominator_fraction *= 2.0;
        --denominator_exponent;
    }
    denom = sqrt(denominator_fraction);
    denominator_exponent /= 2;

    positive_product = fractions[0] * fractions[1];
    negative_product = fractions[2] * fractions[3];
    positive_exponent = exponents[0] + exponents[1];
    negative_exponent = exponents[2] + exponents[3];
    /* Zero products must not set the alignment scale for a tiny nonzero one. */
    numerator_exponent = positive_product == 0.0 ? negative_exponent :
                         negative_product == 0.0 ? positive_exponent :
                         positive_exponent > negative_exponent ?
                         positive_exponent : negative_exponent;
    numerator_fraction = scalbn(positive_product, positive_exponent - numerator_exponent) -
                         scalbn(negative_product, negative_exponent - numerator_exponent);
    *out_value = scalbn(numerator_fraction / denom,
                        numerator_exponent - denominator_exponent);
    return 1;
}

int top_matrix_confusion_informedness_for_class(const top_matrix* mat,
                                                size_t class_index,
                                                double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double recall_value;
    double specificity_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_recall_for_class(mat, class_index, &recall_value)) {
        return 0;
    }

    if (!top_matrix_confusion_specificity_for_class(mat, class_index, &specificity_value)) {
        return 0;
    }

    {
        double sum = recall_value + specificity_value;
        double result = sum - 1.0;
        if (isfinite(recall_value) && isfinite(specificity_value) && isfinite(sum)) {
            double compensation;
            if (fabs(recall_value) >= fabs(specificity_value)) {
                compensation = (recall_value - sum) + specificity_value;
            } else {
                compensation = (specificity_value - sum) + recall_value;
            }
            /* Retain a tiny rate when the other rate is one, without
             * changing the order used for cancelling large signed rates. */
            if (fabs(sum) >= 1.0) {
                compensation += (sum - result) - 1.0;
            } else {
                compensation += (-1.0 - result) + sum;
            }
            result += compensation;
        }
        *out_value = result;
    }
    return 1;
}

int top_matrix_confusion_markedness_for_class(const top_matrix* mat,
                                              size_t class_index,
                                              double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double precision_value;
    double npv_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_precision_for_class(mat, class_index, &precision_value)) {
        return 0;
    }

    if (!top_matrix_confusion_negative_predictive_value_for_class(mat, class_index, &npv_value)) {
        return 0;
    }

    {
        double sum = precision_value + npv_value;
        double result = sum - 1.0;
        if (isfinite(precision_value) && isfinite(npv_value) && isfinite(sum)) {
            double compensation;
            if (fabs(precision_value) >= fabs(npv_value)) {
                compensation = (precision_value - sum) + npv_value;
            } else {
                compensation = (npv_value - sum) + precision_value;
            }
            /* Retain a tiny rate when the other rate is one, without
             * changing the order used for cancelling large signed rates. */
            if (fabs(sum) >= 1.0) {
                compensation += (sum - result) - 1.0;
            } else {
                compensation += (-1.0 - result) + sum;
            }
            result += compensation;
        }
        *out_value = result;
    }
    return 1;
}

int top_matrix_confusion_macro_matthews_corrcoef(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_matthews_corrcoef_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_matthews_corrcoef_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_matthews_corrcoef(const top_matrix* mat,
                                                    double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_matthews_corrcoef_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite terms; retain undefined class propagation. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_matthews_corrcoef_for_class(
                    mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_macro_informedness(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_informedness_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_informedness_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_informedness(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_informedness_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_informedness_for_class(mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_macro_markedness(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_markedness_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_markedness_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_markedness(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_markedness_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_markedness_for_class(mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_micro_informedness(const top_matrix* mat,
                                            double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double recall_value;
    double specificity_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_micro_recall(mat, &recall_value)) {
        return 0;
    }

    if (!top_matrix_confusion_micro_specificity(mat, &specificity_value)) {
        return 0;
    }

    *out_value = recall_value + specificity_value - 1.0;
    return 1;
}

int top_matrix_confusion_micro_markedness(const top_matrix* mat,
                                          double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double precision_value;
    double npv_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_micro_precision(mat, &precision_value)) {
        return 0;
    }

    if (!top_matrix_confusion_micro_negative_predictive_value(mat, &npv_value)) {
        return 0;
    }

    *out_value = precision_value + npv_value - 1.0;
    return 1;
}

int top_matrix_confusion_expected_accuracy(const top_matrix* mat,
                                           double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_count = 0.0;
    double scaled_total = 0.0;
    double total_compensation = 0.0;
    double row_sum_value;
    double col_sum_value;
    double marginal_scale;
    double normalized_sum;
    double scaled_value;
    double next_sum;
    double contribution;
    double accumulator = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        const double magnitude = fabs(mat->data[i]);

        if (magnitude > maximum_count) {
            maximum_count = magnitude;
        }
    }

    if (maximum_count == 0.0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_value = mat->data[i] / maximum_count;
        next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
    }

    scaled_total += total_compensation;
    if (scaled_total <= 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &marginal_scale,
                                       &normalized_sum)) {
            return 0;
        }
        row_sum_value = (marginal_scale / maximum_count) * normalized_sum;

        if (!top_matrix_col_scaled_sum(mat, class_index, &marginal_scale,
                                       &normalized_sum)) {
            return 0;
        }
        col_sum_value = (marginal_scale / maximum_count) * normalized_sum;

        contribution = (row_sum_value / scaled_total) *
                       (col_sum_value / scaled_total);
        if (!isfinite(contribution) || !isfinite(accumulator + contribution)) {
            return 0;
        }

        accumulator += contribution;
    }

    *out_value = accumulator;
    return 1;
}

int top_matrix_confusion_cohens_kappa(const top_matrix* mat,
                                      double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double observed_value;
    double expected_value;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_accuracy(mat, &observed_value)) {
        return 0;
    }

    if (!top_matrix_confusion_expected_accuracy(mat, &expected_value)) {
        return 0;
    }

    denom = 1.0 - expected_value;

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = (observed_value - expected_value) / denom;
    return 1;
}

/* Accumulate binary floating-point entries as integers in units of the
 * smallest subnormal. Separate signs preserve cancellation exactly, with
 * enough carry space for every entry addressable by size_t. */
_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG <= 64,
               "Jaccard exact accumulation requires binary doubles of at most 64 significand bits");
#define TOP_JACCARD_UNIT_EXP (DBL_MIN_EXP - DBL_MANT_DIG)
#define TOP_JACCARD_WORDS ((DBL_MAX_EXP - TOP_JACCARD_UNIT_EXP + \
                            (int)(sizeof(size_t) * CHAR_BIT) + 31) / 32)

static void top_jaccard_add_word(uint32_t* words, size_t index, uint64_t value) {
    while (value != 0u) {
        const uint64_t sum = (uint64_t)words[index] + (uint32_t)value;
        words[index++] = (uint32_t)sum;
        value = (value >> 32) + (sum >> 32);
    }
}

static void top_jaccard_accumulate(uint32_t* positive, uint32_t* negative, double value) {
    int exponent;
    int shift;
    unsigned offset;
    size_t index;
    uint64_t significand;
    uint32_t* words;
    double fraction;

    if (value == 0.0) {
        return;
    }
    words = value < 0.0 ? negative : positive;
    fraction = frexp(fabs(value), &exponent);
    significand = (uint64_t)scalbn(fraction, DBL_MANT_DIG);
    shift = exponent - DBL_MIN_EXP;
    if (shift < 0) {
        /* Subnormals have trailing zero significand bits from frexp. */
        significand >>= (unsigned)(-shift);
        shift = 0;
    }
    index = (size_t)shift / 32u;
    offset = (unsigned)shift % 32u;
    while (significand != 0u) {
        top_jaccard_add_word(words, index++, (uint64_t)(uint32_t)significand << offset);
        significand >>= 32;
    }
}

static double top_jaccard_ratio(uint32_t* positive, uint32_t* negative, double numerator) {
    size_t count = TOP_JACCARD_WORDS;
    size_t i;
    uint64_t borrow = 0;
    uint32_t* larger;
    const uint32_t* smaller;
    int sign;
    int numerator_exponent;
    double denominator = 0.0;
    double numerator_fraction;

    while (count > 0u && positive[count - 1u] == negative[count - 1u]) {
        --count;
    }
    if (count == 0u) {
        return 0.0; /* The documented exact-zero-union convention. */
    }
    sign = positive[count - 1u] > negative[count - 1u] ? 1 : -1;
    larger = sign > 0 ? positive : negative;
    smaller = sign > 0 ? negative : positive;
    for (i = 0; i < TOP_JACCARD_WORDS; ++i) {
        const uint64_t subtrahend = (uint64_t)smaller[i] + borrow;
        const uint64_t digit = larger[i];
        larger[i] = (uint32_t)(digit - subtrahend);
        borrow = digit < subtrahend;
    }
    count = TOP_JACCARD_WORDS;
    while (larger[count - 1u] == 0u) {
        --count;
    }
    /* Convert only after cancellation. The leading three words provide
     * at least 65 significant bits; keep the power of two separate. */
    for (i = 0; i < count && i < 3u; ++i) {
        denominator += scalbn((double)larger[count - 1u - i], -(int)(32u * i));
    }
    numerator_fraction = frexp(numerator, &numerator_exponent);
    return scalbn((double)sign * numerator_fraction / denominator,
                  numerator_exponent - TOP_JACCARD_UNIT_EXP - (int)(32u * (count - 1u)));
}

int top_matrix_confusion_jaccard_for_class(const top_matrix* mat,
                                           size_t class_index,
                                           double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t i;
    uint32_t positive[TOP_JACCARD_WORDS] = {0};
    uint32_t negative[TOP_JACCARD_WORDS] = {0};

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    /* TP is counted once; every other selected row/column entry once. */
    for (i = 0; i < mat->rows; ++i) {
        top_jaccard_accumulate(positive, negative, mat->data[class_index * mat->cols + i]);
        if (i != class_index) {
            top_jaccard_accumulate(positive, negative, mat->data[i * mat->cols + class_index]);
        }
    }
    *out_value = top_jaccard_ratio(positive, negative,
                                  mat->data[class_index * mat->cols + class_index]);
    return 1;
}

int top_matrix_confusion_macro_jaccard(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_jaccard_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_jaccard_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_jaccard(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_jaccard_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_jaccard_for_class(mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_fowlkes_mallows_for_class(const top_matrix* mat,
                                                   size_t class_index,
                                                   double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double precision_value;
    double recall_value;
    double precision_fraction;
    double recall_fraction;
    double product_fraction;
    int precision_exponent;
    int recall_exponent;
    int product_exponent;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_precision_for_class(mat, class_index, &precision_value)) {
        return 0;
    }

    if (!top_matrix_confusion_recall_for_class(mat, class_index, &recall_value)) {
        return 0;
    }

    if (!isfinite(precision_value) || !isfinite(recall_value)) {
        /* Preserve the previous undefined-result propagation when an
         * intermediate metric itself is nonfinite. */
        *out_value = NAN;
        return 1;
    }

    /* Multiplying normalized fractions cannot underflow for nonzero metrics.
     * Keep their powers of two separate, including through the square root. */
    precision_fraction = frexp(precision_value, &precision_exponent);
    recall_fraction = frexp(recall_value, &recall_exponent);
    product_fraction = precision_fraction * recall_fraction;
    product_exponent = precision_exponent + recall_exponent;
    if (product_exponent % 2 != 0) {
        product_fraction *= 2.0;
        --product_exponent;
    }
    *out_value = scalbn(sqrt(product_fraction), product_exponent / 2);
    return 1;
}

int top_matrix_confusion_macro_fowlkes_mallows(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_fowlkes_mallows_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_fowlkes_mallows_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_fowlkes_mallows(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_fowlkes_mallows_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_fowlkes_mallows_for_class(mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_micro_jaccard(const top_matrix* mat,
                                       double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_tp = 0.0;
    double scaled_denom = 0.0;
    double tp_compensation = 0.0;
    double denom_compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    /* Summed TP is the diagonal; summed FP and FN each contain every
     * off-diagonal entry once. The denominator therefore counts diagonal
     * entries once and off-diagonal entries twice, without raw count APIs. */
    for (i = 0; i < element_count; ++i) {
        maximum_value = fmax(maximum_value, fabs(mat->data[i]));
    }
    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (i = 0; i < element_count; ++i) {
        int diagonal = i / mat->cols == i % mat->cols;
        double scaled_value = mat->data[i] / maximum_value;
        double term = diagonal ? scaled_value : 2.0 * scaled_value;
        double next_sum = scaled_denom + term;
        if (fabs(scaled_denom) >= fabs(term)) {
            denom_compensation += (scaled_denom - next_sum) + term;
        } else {
            denom_compensation += (term - next_sum) + scaled_denom;
        }
        scaled_denom = next_sum;
        if (diagonal) {
            next_sum = scaled_tp + scaled_value;
            if (fabs(scaled_tp) >= fabs(scaled_value)) {
                tp_compensation += (scaled_tp - next_sum) + scaled_value;
            } else {
                tp_compensation += (scaled_value - next_sum) + scaled_tp;
            }
            scaled_tp = next_sum;
        }
    }
    denom = scaled_denom + denom_compensation;
    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    *out_value = (scaled_tp + tp_compensation) / denom;
    return 1;
}

int top_matrix_confusion_micro_fowlkes_mallows(const top_matrix* mat,
                                               double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    double precision_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_confusion_micro_precision(mat, &precision_value)) {
        return 0;
    }

    /* Micro precision equals micro recall over the full matrix, so the
     * geometric mean is |precision|, including signed finite inputs.
     * Retain NaN propagation for nonfinite intermediate ratios. */
    *out_value = isfinite(precision_value) ? fabs(precision_value) : NAN;
    return 1;
}

int top_matrix_confusion_dice_for_class(const top_matrix* mat,
                                        size_t class_index,
                                        double* out_value) {
    size_t element_count;
    size_t matrix_bytes;
    size_t i;
    size_t side;
    double tp_value;
    double maximum_value = 0.0;
    double compensation = 0.0;
    double denom;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    /* Scale only the contributing row and column before summation.
     * Neither raw FP/FN nor the doubled raw TP needs to fit in a double. */
    for (i = 0; i < mat->rows; ++i) {
        maximum_value = fmax(maximum_value, fabs(mat->data[class_index * mat->cols + i]));
        maximum_value = fmax(maximum_value, fabs(mat->data[i * mat->cols + class_index]));
    }

    if (maximum_value == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    tp_value = mat->data[class_index * mat->cols + class_index] / maximum_value;
    denom = 2.0 * tp_value;
    for (i = 0; i < mat->rows; ++i) {
        double values[2];
        if (i == class_index) {
            continue; /* The diagonal already contributes twice. */
        }
        values[0] = mat->data[class_index * mat->cols + i] / maximum_value;
        values[1] = mat->data[i * mat->cols + class_index] / maximum_value;
        for (side = 0; side < 2; ++side) {
            double next_sum = denom + values[side];
            if (fabs(denom) >= fabs(values[side])) {
                compensation += (denom - next_sum) + values[side];
            } else {
                compensation += (values[side] - next_sum) + denom;
            }
            denom = next_sum;
        }
    }
    denom += compensation;

    if (denom == 0.0) {
        *out_value = 0.0;
        return 1;
    }

    *out_value = (2.0 * tp_value) / denom;
    return 1;
}

int top_matrix_confusion_macro_dice(const top_matrix* mat,
                                         double* out_value) {
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double class_value;
    double accumulator = 0.0;
    double maximum_metric = 0.0;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    int all_metrics_finite = 1;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_confusion_dice_for_class(mat, class_index, &class_value)) {
            return 0;
        }

        accumulator += class_value;
        if (!isfinite(class_value)) {
            all_metrics_finite = 0;
        } else {
            maximum_metric = fmax(maximum_metric, fabs(class_value));
        }
    }

    if (!all_metrics_finite) {
        /* Preserve the legacy propagation of nonfinite derived metrics. */
        *out_value = accumulator / (double)mat->rows;
        return 1;
    }
    if (maximum_metric == 0.0) {
        *out_value = 0.0;
        return 1;
    }
    for (class_index = 0; class_index < mat->rows; ++class_index) {
        double scaled_value;
        double next_sum;
        if (!top_matrix_confusion_dice_for_class(mat, class_index, &class_value)) {
            return 0;
        }
        scaled_value = class_value / maximum_metric;
        next_sum = scaled_sum + scaled_value;
        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }
    /* Average in the scaled domain before restoring magnitude. */
    *out_value = ((scaled_sum + compensation) / (double)mat->rows) * maximum_metric;
    return 1;
}

int top_matrix_confusion_weighted_dice(const top_matrix* mat,
                                            double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_confusion_dice_for_class(mat, class_index, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            /* Subnormal products can lose significant relative precision
             * even when they do not round all the way to zero. */
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            /* Compensate finite sums only; preserve ordinary propagation
             * when a derived product or the accumulation is nonfinite. */
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        /* Rebuild finite products in an exponent-aligned domain. Do not
         * materialize an overflowing or underflowing product before division. */
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_dice_for_class(mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_micro_dice(const top_matrix* mat,
                                    double* out_value) {
    /* Summed FP and FN both equal the off-diagonal sum. Therefore
     * 2*TP / (2*TP + FP + FN) equals diagonal / total for the full matrix.
     * Micro precision provides the same validation and zero-total convention,
     * without forming overflowing raw counts or doubling them. */
    return top_matrix_confusion_micro_precision(mat, out_value);
}

int top_matrix_confusion_prevalence_for_class(const top_matrix* mat,
                                              size_t class_index,
                                              double* out_value) {
    size_t row;
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_actual_count = 0.0;
    double scaled_total = 0.0;
    double scaled_value;
    double total_compensation = 0.0;
    double actual_compensation = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            if (fabs(mat->data[row * mat->cols + col]) > maximum_value) {
                maximum_value = fabs(mat->data[row * mat->cols + col]);
            }
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            scaled_value = mat->data[row * mat->cols + col] / maximum_value;
            {
                double next_sum = scaled_total + scaled_value;
                if (fabs(scaled_total) >= fabs(scaled_value)) {
                    total_compensation += (scaled_total - next_sum) + scaled_value;
                } else {
                    total_compensation += (scaled_value - next_sum) + scaled_total;
                }
                scaled_total = next_sum;
            }
            if (row == class_index) {
                double next_sum = scaled_actual_count + scaled_value;
                if (fabs(scaled_actual_count) >= fabs(scaled_value)) {
                    actual_compensation += (scaled_actual_count - next_sum) + scaled_value;
                } else {
                    actual_compensation += (scaled_value - next_sum) + scaled_actual_count;
                }
                scaled_actual_count = next_sum;
            }
        }
    }

    scaled_total += total_compensation;
    scaled_actual_count += actual_compensation;
    if (scaled_total <= 0.0) {
        return 0;
    }

    *out_value = scaled_actual_count / scaled_total;
    return 1;
}

int top_matrix_confusion_detection_rate_for_class(const top_matrix* mat,
                                                  size_t class_index,
                                                  double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_tp;
    double scaled_total = 0.0;
    double total_compensation = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->rows) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        double scaled_value = mat->data[i] / maximum_value;
        double next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
    }
    scaled_tp = mat->data[class_index * mat->cols + class_index] / maximum_value;

    scaled_total += total_compensation;
    if (scaled_total <= 0.0) {
        return 0;
    }

    *out_value = scaled_tp / scaled_total;
    return 1;
}

int top_matrix_confusion_detection_prevalence_for_class(const top_matrix* mat,
                                              size_t class_index,
                                              double* out_value) {
    size_t row;
    size_t col;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_predicted_count = 0.0;
    double scaled_total = 0.0;
    double scaled_value;
    double total_compensation = 0.0;
    double predicted_compensation = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat) || !top_matrix_all_finite(mat) ||
        class_index >= mat->cols) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            if (fabs(mat->data[row * mat->cols + col]) > maximum_value) {
                maximum_value = fabs(mat->data[row * mat->cols + col]);
            }
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (row = 0; row < mat->rows; ++row) {
        for (col = 0; col < mat->cols; ++col) {
            scaled_value = mat->data[row * mat->cols + col] / maximum_value;
            {
                double next_sum = scaled_total + scaled_value;
                if (fabs(scaled_total) >= fabs(scaled_value)) {
                    total_compensation += (scaled_total - next_sum) + scaled_value;
                } else {
                    total_compensation += (scaled_value - next_sum) + scaled_total;
                }
                scaled_total = next_sum;
            }
            if (col == class_index) {
                double next_sum = scaled_predicted_count + scaled_value;
                if (fabs(scaled_predicted_count) >= fabs(scaled_value)) {
                    predicted_compensation += (scaled_predicted_count - next_sum) + scaled_value;
                } else {
                    predicted_compensation += (scaled_value - next_sum) + scaled_predicted_count;
                }
                scaled_predicted_count = next_sum;
            }
        }
    }

    scaled_total += total_compensation;
    scaled_predicted_count += predicted_compensation;
    if (scaled_total <= 0.0) {
        return 0;
    }

    *out_value = scaled_predicted_count / scaled_total;
    return 1;
}

int top_matrix_confusion_macro_prevalence(const top_matrix* mat,
                                          double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_total = 0.0;
    double compensation = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        maximum_value = fmax(maximum_value, fabs(mat->data[i]));
    }
    if (maximum_value == 0.0) {
        return 0;
    }
    for (i = 0; i < element_count; ++i) {
        double scaled_value = mat->data[i] / maximum_value;
        double next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;
    }
    if (scaled_total + compensation <= 0.0) {
        return 0;
    }

    /* Row totals partition the matrix total. Cancel the common positive
     * denominator before forming potentially unrepresentable class ratios. */
    *out_value = 1.0 / (double)mat->rows;
    return 1;
}

int top_matrix_confusion_macro_detection_rate(const top_matrix* mat, double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_count = 0.0;
    double scaled_trace = 0.0;
    double scaled_total = 0.0;
    double trace_compensation = 0.0;
    double total_compensation = 0.0;
    double scaled_value;
    double next_sum;
    double trace_fraction;
    double total_fraction;
    int trace_exponent;
    int total_exponent;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat) || !top_matrix_is_square(mat)) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        const double magnitude = fabs(mat->data[i]);

        if (magnitude > maximum_count) {
            maximum_count = magnitude;
        }
    }

    if (maximum_count == 0.0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_value = mat->data[i] / maximum_count;
        next_sum = scaled_total + scaled_value;
        if (fabs(scaled_total) >= fabs(scaled_value)) {
            total_compensation += (scaled_total - next_sum) + scaled_value;
        } else {
            total_compensation += (scaled_value - next_sum) + scaled_total;
        }
        scaled_total = next_sum;

        if (i / mat->cols == i % mat->cols) {
            next_sum = scaled_trace + scaled_value;
            if (fabs(scaled_trace) >= fabs(scaled_value)) {
                trace_compensation += (scaled_trace - next_sum) + scaled_value;
            } else {
                trace_compensation += (scaled_value - next_sum) + scaled_trace;
            }
            scaled_trace = next_sum;
        }
    }

    scaled_total += total_compensation;
    if (scaled_total <= 0.0) {
        return 0;
    }

    scaled_trace += trace_compensation;
    /* Divide normalized fractions and include the class average before
     * restoring the exponent, avoiding an overflowing trace/total ratio. */
    trace_fraction = frexp(scaled_trace, &trace_exponent);
    total_fraction = frexp(scaled_total, &total_exponent);
    *out_value = scalbn((trace_fraction / total_fraction) / (double)mat->rows,
                        trace_exponent - total_exponent);
    return 1;
}

int top_matrix_confusion_macro_detection_prevalence(const top_matrix* mat,
                                                    double* out_value) {
    /* Columns and rows both partition the same total in a square matrix.
     * Reuse positive-total validation and the 1 / class_count identity. */
    return top_matrix_confusion_macro_prevalence(mat, out_value);
}

/* Optional validation for ordinary confusion counts. Signed metric support
 * remains available; callers opt into the nonnegative-count domain explicitly. */
int top_matrix_confusion_counts_are_valid(const top_matrix* mat) {
    size_t i;
    if (!top_matrix_is_valid(mat) || !top_matrix_is_square(mat) || mat->rows == 0) return 0;
    for (i = 0; i < mat->rows * mat->cols; ++i)
        if (!isfinite(mat->data[i]) || mat->data[i] < 0.0) return 0;
    return 1;
}

static double top_matrix_scaled_total_cached(const top_matrix* mat, double scale) {
    size_t i;
    double sum = 0, correction = 0;
    for (i = 0; i < mat->rows * mat->cols; ++i) {
        double value = mat->data[i] / scale;
        double next = sum + value;
        correction += fabs(sum) >= fabs(value) ? (sum - next) + value : (value - next) + sum;
        sum = next;
    }
    return sum + correction;
}

/* 0 diagonal/total, 1 column/total, 2 row/total. Total is cached once,
 * reducing the weighted routines from cubic to quadratic work. */
static int top_matrix_cached_class_rate(const top_matrix* mat, size_t index, int kind,
                                         double scale, double total, double* out) {
    size_t i;
    double sum = 0, correction = 0;
    if (!(total > 0)) return 0;
    if (kind == 0) { *out = (mat->data[index * mat->cols + index] / scale) / total; return 1; }
    for (i = 0; i < mat->rows; ++i) {
        double value = mat->data[kind == 1 ? i * mat->cols + index : index * mat->cols + i] / scale;
        double next = sum + value;
        correction += fabs(sum) >= fabs(value) ? (sum - next) + value : (value - next) + sum;
        sum = next;
    }
    *out = (sum + correction) / total;
    return 1;
}

int top_matrix_confusion_weighted_detection_rate(const top_matrix* mat,
                                                 double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double cached_total;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    cached_total = top_matrix_scaled_total_cached(mat, maximum_value);

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_cached_class_rate(mat, class_index, 0, maximum_value, cached_total, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_cached_class_rate(mat, class_index, 0, maximum_value, cached_total, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_weighted_detection_prevalence(const top_matrix* mat,
                                                       double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double cached_total;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    cached_total = top_matrix_scaled_total_cached(mat, maximum_value);

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_cached_class_rate(mat, class_index, 1, maximum_value, cached_total, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_confusion_detection_prevalence_for_class(
                    mat, class_index, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_weighted_prevalence(const top_matrix* mat,
                                             double* out_value) {
    size_t class_index;
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double support_value;
    double metric_value;
    double maximum_value = 0.0;
    double cached_total;
    double support_scale;
    double normalized_support;
    double scaled_weighted_sum = 0.0;
    double scaled_total_support = 0.0;
    double weighted_compensation = 0.0;
    double support_compensation = 0.0;
    int all_metrics_finite = 1;
    int have_product = 0;
    int underflowed_product = 0;
    int maximum_product_exponent = 0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    cached_total = top_matrix_scaled_total_cached(mat, maximum_value);

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                       &normalized_support)) {
            return 0;
        }
        support_value = (support_scale / maximum_value) * normalized_support;

        if (!top_matrix_cached_class_rate(mat, class_index, 2, maximum_value, cached_total, &metric_value)) {
            return 0;
        }

        if (!isfinite(metric_value)) {
            all_metrics_finite = 0;
        } else if (support_value != 0.0 && metric_value != 0.0) {
            int support_exponent;
            int metric_exponent;
            (void)frexp(support_value, &support_exponent);
            (void)frexp(metric_value, &metric_exponent);
            if (!have_product || support_exponent + metric_exponent > maximum_product_exponent) {
                maximum_product_exponent = support_exponent + metric_exponent;
            }
            have_product = 1;
        }
        {
            double term = support_value * metric_value;
            double next_sum = scaled_weighted_sum + term;
            if ((term == 0.0 || fpclassify(term) == FP_SUBNORMAL) &&
                support_value != 0.0 && metric_value != 0.0) {
                underflowed_product = 1;
            }
            if (isfinite(next_sum) && isfinite(scaled_weighted_sum) && isfinite(term)) {
                if (fabs(scaled_weighted_sum) >= fabs(term)) {
                    weighted_compensation += (scaled_weighted_sum - next_sum) + term;
                } else {
                    weighted_compensation += (term - next_sum) + scaled_weighted_sum;
                }
            } else {
                weighted_compensation = 0.0;
            }
            scaled_weighted_sum = next_sum;
        }
        {
            double next_sum = scaled_total_support + support_value;
            if (fabs(scaled_total_support) >= fabs(support_value)) {
                support_compensation += (scaled_total_support - next_sum) + support_value;
            } else {
                support_compensation += (support_value - next_sum) + scaled_total_support;
            }
            scaled_total_support = next_sum;
        }
    }

    scaled_total_support += support_compensation;
    scaled_weighted_sum += weighted_compensation;
    if (scaled_total_support <= 0.0) {
        return 0;
    }

    if ((!isfinite(scaled_weighted_sum) || underflowed_product) &&
        all_metrics_finite && have_product) {
        double product_sum = 0.0;
        double product_compensation = 0.0;
        double total_fraction;
        double sum_fraction;
        int total_exponent;
        int sum_exponent;
        for (class_index = 0; class_index < mat->rows; ++class_index) {
            double support_fraction;
            double metric_fraction;
            double term;
            double next_sum;
            int support_exponent;
            int metric_exponent;
            if (!top_matrix_row_scaled_sum(mat, class_index, &support_scale,
                                           &normalized_support) ||
                !top_matrix_cached_class_rate(mat, class_index, 2, maximum_value, cached_total, &metric_value)) {
                return 0;
            }
            support_value = (support_scale / maximum_value) * normalized_support;
            if (support_value == 0.0 || metric_value == 0.0) {
                continue;
            }
            support_fraction = frexp(support_value, &support_exponent);
            metric_fraction = frexp(metric_value, &metric_exponent);
            term = scalbn(support_fraction * metric_fraction,
                          support_exponent + metric_exponent - maximum_product_exponent);
            next_sum = product_sum + term;
            if (fabs(product_sum) >= fabs(term)) {
                product_compensation += (product_sum - next_sum) + term;
            } else {
                product_compensation += (term - next_sum) + product_sum;
            }
            product_sum = next_sum;
        }
        sum_fraction = frexp(product_sum + product_compensation, &sum_exponent);
        total_fraction = frexp(scaled_total_support, &total_exponent);
        *out_value = scalbn(sum_fraction / total_fraction,
                            maximum_product_exponent + sum_exponent - total_exponent);
        return 1;
    }
    *out_value = scaled_weighted_sum / scaled_total_support;
    return 1;
}

int top_matrix_confusion_micro_prevalence(const top_matrix* mat,
                                          double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum_actual = 0.0;
    double scaled_total = 0.0;
    double scaled_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_value = mat->data[i] / maximum_value;
        scaled_sum_actual += scaled_value;
        scaled_total += scaled_value;
    }

    if (scaled_total <= 0.0) {
        return 0;
    }

    *out_value = (scaled_sum_actual / scaled_total) / (double)mat->rows;
    return 1;
}

int top_matrix_confusion_micro_detection_rate(const top_matrix* mat,
                                              double* out_value) {
    size_t i;
    size_t class_index;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum_tp = 0.0;
    double scaled_total = 0.0;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_total += mat->data[i] / maximum_value;
    }

    for (class_index = 0; class_index < mat->rows; ++class_index) {
        scaled_sum_tp +=
            mat->data[class_index * mat->cols + class_index] / maximum_value;
    }

    if (scaled_total <= 0.0) {
        return 0;
    }

    *out_value = (scaled_sum_tp / scaled_total) / (double)mat->rows;
    return 1;
}

int top_matrix_confusion_micro_detection_prevalence(const top_matrix* mat,
                                                    double* out_value) {
    size_t i;
    size_t element_count;
    size_t matrix_bytes;
    double maximum_value = 0.0;
    double scaled_sum_predicted = 0.0;
    double scaled_total = 0.0;
    double scaled_value;

    if (mat == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_matrix_is_valid(mat)) {
        return 0;
    }

    element_count = (mat->rows == 0 && mat->cols == 0) ?
                    0u : mat->rows * mat->cols;
    matrix_bytes = element_count * sizeof(double);
    if (top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         mat->data, matrix_bytes)) {
        return 0;
    }

    if (!top_matrix_is_square(mat)) {
        return 0;
    }

    if (!top_matrix_all_finite(mat)) {
        return 0;
    }

    if (mat->rows == 0 || mat->cols == 0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        if (fabs(mat->data[i]) > maximum_value) {
            maximum_value = fabs(mat->data[i]);
        }
    }

    if (maximum_value == 0.0) {
        return 0;
    }

    for (i = 0; i < element_count; ++i) {
        scaled_value = mat->data[i] / maximum_value;
        scaled_sum_predicted += scaled_value;
        scaled_total += scaled_value;
    }

    if (scaled_total <= 0.0) {
        return 0;
    }

    *out_value = (scaled_sum_predicted / scaled_total) / (double)mat->rows;
    return 1;
}

int top_matrix_confusion_lift_for_class(const top_matrix* mat, size_t class_index, double* out_value) {
    size_t i;
    double scale = 0, total, row_scale, row_sum, col_scale, col_sum;
    double factors[7];
    double fraction = 1;
    int exponent = 0;
    if (mat == NULL || out_value == NULL || !top_matrix_is_valid(mat) ||
        !top_matrix_is_square(mat) || !top_matrix_all_finite(mat) || class_index >= mat->rows ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value), mat, sizeof(*mat)) ||
        top_matrix_memory_ranges_overlap(out_value, sizeof(*out_value), mat->data, mat->rows * mat->cols * sizeof(double))) return 0;
    for (i = 0; i < mat->rows * mat->cols; ++i) if (fabs(mat->data[i]) > scale) scale = fabs(mat->data[i]);
    if (scale == 0) return 0;
    total = top_matrix_scaled_total_cached(mat, scale);
    if (!(total > 0) || !top_matrix_row_scaled_sum(mat, class_index, &row_scale, &row_sum) ||
        !top_matrix_col_scaled_sum(mat, class_index, &col_scale, &col_sum)) return 0;
    if (row_sum == 0 || col_sum == 0 || mat->data[class_index * mat->cols + class_index] == 0) {
        *out_value = 0; return 1;
    }
    /* TP*total/(actual*predicted), keeping every scale as mantissa/exponent. */
    factors[0] = mat->data[class_index * mat->cols + class_index]; factors[1] = scale; factors[2] = total;
    factors[3] = row_scale; factors[4] = row_sum; factors[5] = col_scale; factors[6] = col_sum;
    for (i = 0; i < 7; ++i) {
        int e;
        double f = frexp(factors[i], &e);
        if (i < 3) { fraction *= f; exponent += e; }
        else { fraction /= f; exponent -= e; }
    }
    *out_value = scalbn(fraction, exponent);
    return 1;
}
