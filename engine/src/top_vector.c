#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "top_vector.h"

static int top_vector_memory_ranges_overlap(const void* a, size_t a_bytes,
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

void top_vector_set_empty(top_vector* vec) {
    if (vec == NULL) {
        return;
    }

    vec->length = 0;
    vec->data = NULL;
}

int top_vector_is_valid(const top_vector* vec) {
    if (vec == NULL) {
        return 0;
    }

    if (vec->length == 0 && vec->data == NULL) {
        return 1;
    }

    if (vec->length > 0 && vec->length <= SIZE_MAX / sizeof(double) &&
        vec->data != NULL) {
        return !top_vector_memory_ranges_overlap(vec, sizeof(*vec),
                                                 vec->data,
                                                 vec->length * sizeof(double));
    }

    return 0;
}

int top_vector_same_shape(const top_vector* a, const top_vector* b) {
    if (a == NULL || b == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(a) || !top_vector_is_valid(b)) {
        return 0;
    }

    return (a->length == b->length);
}

int top_vector_equal(const top_vector* a, const top_vector* b) {
    size_t i;

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    if (a->length == 0) {
        return 1;
    }

    for (i = 0; i < a->length; ++i) {
        if (a->data[i] != b->data[i]) {
            return 0;
        }
    }

    return 1;
}

int top_vector_create(top_vector* vec, size_t length) {
    if (vec == NULL) {
        return 0;
    }

    if (length == 0) {
        top_vector_set_empty(vec);
        return 1;
    }

    top_vector_set_empty(vec);

    if (length > SIZE_MAX / sizeof(double)) {
        return 0;
    }

    vec->data = (double*)malloc(length * sizeof(double));
    if (vec->data == NULL) {
        top_vector_set_empty(vec);
        return 0;
    }

    vec->length = length;
    return 1;
}

int top_vector_resize(top_vector* vec, size_t new_length) {
    double* new_data;
    size_t i;
    size_t copy_count;
    size_t old_length;
    double* old_data;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (new_length == vec->length) {
        return 1;
    }

    if (new_length == 0) {
        top_vector_destroy(vec);
        return 1;
    }

    if (new_length > SIZE_MAX / sizeof(double)) {
        return 0;
    }

    new_data = (double*)malloc(new_length * sizeof(double));
    if (new_data == NULL) {
        return 0;
    }

    old_length = vec->length;
    old_data = vec->data;
    copy_count = (old_length < new_length) ? old_length : new_length;

    for (i = 0; i < copy_count; ++i) {
        new_data[i] = old_data[i];
    }

    for (i = copy_count; i < new_length; ++i) {
        new_data[i] = 0.0;
    }

    if (old_data != NULL) {
        free(old_data);
    }

    vec->data = new_data;
    vec->length = new_length;

    return 1;
}

int top_vector_clone(top_vector* dst, const top_vector* src) {
    if (dst == NULL || src == NULL) {
        return 0;
    }

    if (dst == src) {
        return top_vector_is_valid(src);
    }

    if (top_vector_memory_ranges_overlap(dst, sizeof(*dst),
                                         src, sizeof(*src))) {
        return 0;
    }

    if (!top_vector_is_valid(dst) || !top_vector_is_valid(src)) {
        return 0;
    }

    if (dst->data != NULL && src->data != NULL &&
        top_vector_memory_ranges_overlap(dst->data,
                                         dst->length * sizeof(double),
                                         src->data,
                                         src->length * sizeof(double))) {
        return 0;
    }

    top_vector_destroy(dst);

    if (!top_vector_create(dst, src->length)) {
        top_vector_set_empty(dst);
        return 0;
    }

    if (!top_vector_copy(dst, src)) {
        top_vector_destroy(dst);
        return 0;
    }

    return 1;
}

/* mode: 0 disjoint ownership, 1 exact data alias allowed, 2 memmove copy. */
static int top_vector_binary_storage_safe(const top_vector* a, const top_vector* b, int mode) {
    const size_t ab = (a->length) * sizeof(double);
    const size_t bb = (b->length) * sizeof(double);
    if (a == b) return 1;
    if (top_vector_memory_ranges_overlap(a, sizeof(*a), b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(a->data, ab, b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(b->data, bb, a, sizeof(*a))) return 0;
    return mode == 2 || (mode == 1 && a->data == b->data) ||
           !top_vector_memory_ranges_overlap(a->data, ab, b->data, bb);
}

int top_vector_swap(top_vector* a, top_vector* b) {
    size_t temp_length;
    double* temp_data;

    if (a == NULL || b == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(a) || !top_vector_is_valid(b)) {
        return 0;
    }

    if (a == b) {
        return 1;
    }

    if (!top_vector_binary_storage_safe(a, b, 0)) return 0;

    temp_length = a->length;
    temp_data = a->data;

    a->length = b->length;
    a->data = b->data;

    b->length = temp_length;
    b->data = temp_data;

    return 1;
}

int top_vector_dot(const top_vector* a, const top_vector* b, double* out_value) {
    size_t i;
    size_t a_bytes;
    size_t b_bytes;
    double accumulator = 0.0;

    if (out_value == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    a_bytes = a->length * sizeof(double);
    b_bytes = b->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, a_bytes) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, b_bytes)) {
        return 0;
    }

    for (i = 0; i < a->length; ++i) {
        accumulator += a->data[i] * b->data[i];
    }

    *out_value = accumulator;
    return 1;
}

int top_vector_sum(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double accumulator = 0.0;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        accumulator += vec->data[i];
    }

    *out_value = accumulator;
    return 1;
}

int top_vector_scale(top_vector* vec, double factor) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] *= factor;
    }

    return 1;
}

int top_vector_shift_inplace(top_vector* vec, double shift) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] += shift;
    }

    return 1;
}

int top_vector_zero(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = 0.0;
    }

    return 1;
}

int top_vector_mean(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double current_value;
    double divisor;
    double mean_value = 0.0;
    double delta;
    double sum_value;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        if (!top_vector_sum(vec, &sum_value)) {
            return 0;
        }
        *out_value = sum_value / (double)vec->length;
        return 1;
    }

    for (i = 0; i < vec->length; ++i) {
        current_value = vec->data[i];
        divisor = (double)i + 1.0;

        if ((signbit(current_value) != 0) != (signbit(mean_value) != 0)) {
            delta = (current_value / divisor) - (mean_value / divisor);
        } else {
            delta = (current_value - mean_value) / divisor;
        }
        mean_value += delta;
    }

    *out_value = mean_value;
    return 1;
}

int top_vector_l1_norm(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double accumulator = 0.0;
    double current_value;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        current_value = vec->data[i];
        accumulator += (current_value < 0.0) ? -current_value : current_value;
    }

    *out_value = accumulator;
    return 1;
}

int top_vector_max_abs(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double max_value;
    double current_value;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    max_value = vec->data[0];
    max_value = (max_value < 0.0) ? -max_value : max_value;

    for (i = 1; i < vec->length; ++i) {
        current_value = vec->data[i];
        current_value = (current_value < 0.0) ? -current_value : current_value;

        if (current_value > max_value) {
            max_value = current_value;
        }
    }

    *out_value = max_value;
    return 1;
}

int top_vector_argmax_abs(const top_vector* vec, size_t* out_index) {
    size_t i;
    size_t best_index;
    size_t vec_bytes;
    double best_value;
    double current_value;

    if (vec == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    best_index = 0;
    best_value = vec->data[0];
    best_value = (best_value < 0.0) ? -best_value : best_value;

    for (i = 1; i < vec->length; ++i) {
        current_value = vec->data[i];
        current_value = (current_value < 0.0) ? -current_value : current_value;

        if (current_value > best_value) {
            best_value = current_value;
            best_index = i;
        }
    }

    *out_index = best_index;
    return 1;
}

int top_vector_min(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double best_value;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    best_value = vec->data[0];

    for (i = 1; i < vec->length; ++i) {
        if (vec->data[i] < best_value) {
            best_value = vec->data[i];
        }
    }

    *out_value = best_value;
    return 1;
}

int top_vector_max(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double best_value;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    best_value = vec->data[0];

    for (i = 1; i < vec->length; ++i) {
        if (vec->data[i] > best_value) {
            best_value = vec->data[i];
        }
    }

    *out_value = best_value;
    return 1;
}

int top_vector_argmin(const top_vector* vec, size_t* out_index) {
    size_t i;
    size_t best_index;
    size_t vec_bytes;
    double best_value;

    if (vec == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    best_index = 0;
    best_value = vec->data[0];

    for (i = 1; i < vec->length; ++i) {
        if (vec->data[i] < best_value) {
            best_value = vec->data[i];
            best_index = i;
        }
    }

    *out_index = best_index;
    return 1;
}

int top_vector_argmax(const top_vector* vec, size_t* out_index) {
    size_t i;
    size_t best_index;
    size_t vec_bytes;
    double best_value;

    if (vec == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    best_index = 0;
    best_value = vec->data[0];

    for (i = 1; i < vec->length; ++i) {
        if (vec->data[i] > best_value) {
            best_value = vec->data[i];
            best_index = i;
        }
    }

    *out_index = best_index;
    return 1;
}

int top_vector_range(const top_vector* vec, double* out_value) {
    size_t vec_bytes;
    double min_value;
    double max_value;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (!top_vector_min(vec, &min_value)) {
        return 0;
    }

    if (!top_vector_max(vec, &max_value)) {
        return 0;
    }

    *out_value = max_value - min_value;
    return 1;
}

int top_vector_variance_population(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double mean_value;
    double abs_value;
    double abs_mean;
    double diff_scale;
    double scaled_diff;
    double scale_ratio;
    double sum_scale = 0.0;
    double scaled_sum = 0.0;
    double scaled_variance;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_mean(vec, &mean_value)) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        double accumulator = 0.0;
        double diff;

        for (i = 0; i < vec->length; ++i) {
            diff = vec->data[i] - mean_value;
            accumulator += diff * diff;
        }
        *out_value = accumulator / (double)vec->length;
        return 1;
    }

    for (i = 0; i < vec->length; ++i) {
        abs_value = fabs(vec->data[i]);
        abs_mean = fabs(mean_value);

        if ((signbit(vec->data[i]) != 0) != (signbit(mean_value) != 0)) {
            diff_scale = (abs_value > abs_mean) ? abs_value : abs_mean;
            if (diff_scale == 0.0) {
                continue;
            }
            scaled_diff = (abs_value / diff_scale) +
                          (abs_mean / diff_scale);
        } else {
            diff_scale = fabs(vec->data[i] - mean_value);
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

    scaled_variance = scaled_sum / (double)vec->length;
    *out_value = sum_scale * (sum_scale * scaled_variance);
    return 1;
}

int top_vector_stddev_population(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double mean_value;
    double abs_value;
    double abs_mean;
    double diff_scale;
    double scaled_diff;
    double scale_ratio;
    double sum_scale = 0.0;
    double scaled_sum = 0.0;
    double variance_value;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        if (!top_vector_variance_population(vec, &variance_value)) {
            return 0;
        }
        *out_value = sqrt(variance_value);
        return 1;
    }

    if (!top_vector_mean(vec, &mean_value)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        abs_value = fabs(vec->data[i]);
        abs_mean = fabs(mean_value);

        if ((signbit(vec->data[i]) != 0) != (signbit(mean_value) != 0)) {
            diff_scale = (abs_value > abs_mean) ? abs_value : abs_mean;
            if (diff_scale == 0.0) {
                continue;
            }
            scaled_diff = (abs_value / diff_scale) +
                          (abs_mean / diff_scale);
        } else {
            diff_scale = fabs(vec->data[i] - mean_value);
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

    *out_value = sum_scale * sqrt(scaled_sum / (double)vec->length);
    return 1;
}

int top_vector_variance_sample(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double mean_value;
    double abs_value;
    double abs_mean;
    double diff_scale;
    double scaled_diff;
    double scale_ratio;
    double sum_scale = 0.0;
    double scaled_sum = 0.0;
    double scaled_variance;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length < 2) {
        return 0;
    }

    if (!top_vector_mean(vec, &mean_value)) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        double accumulator = 0.0;
        double diff;

        for (i = 0; i < vec->length; ++i) {
            diff = vec->data[i] - mean_value;
            accumulator += diff * diff;
        }
        *out_value = accumulator / (double)(vec->length - 1u);
        return 1;
    }

    for (i = 0; i < vec->length; ++i) {
        abs_value = fabs(vec->data[i]);
        abs_mean = fabs(mean_value);

        if ((signbit(vec->data[i]) != 0) != (signbit(mean_value) != 0)) {
            diff_scale = (abs_value > abs_mean) ? abs_value : abs_mean;
            if (diff_scale == 0.0) {
                continue;
            }
            scaled_diff = (abs_value / diff_scale) +
                          (abs_mean / diff_scale);
        } else {
            diff_scale = fabs(vec->data[i] - mean_value);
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

    scaled_variance = scaled_sum / (double)(vec->length - 1u);
    *out_value = sum_scale * (sum_scale * scaled_variance);
    return 1;
}

int top_vector_stddev_sample(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double mean_value;
    double abs_value;
    double abs_mean;
    double diff_scale;
    double scaled_diff;
    double scale_ratio;
    double sum_scale = 0.0;
    double scaled_sum = 0.0;
    double variance_value;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length < 2u) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        if (!top_vector_variance_sample(vec, &variance_value)) {
            return 0;
        }
        *out_value = sqrt(variance_value);
        return 1;
    }

    if (!top_vector_mean(vec, &mean_value)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        abs_value = fabs(vec->data[i]);
        abs_mean = fabs(mean_value);

        if ((signbit(vec->data[i]) != 0) != (signbit(mean_value) != 0)) {
            diff_scale = (abs_value > abs_mean) ? abs_value : abs_mean;
            if (diff_scale == 0.0) {
                continue;
            }
            scaled_diff = (abs_value / diff_scale) +
                          (abs_mean / diff_scale);
        } else {
            diff_scale = fabs(vec->data[i] - mean_value);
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

    *out_value = sum_scale *
                 sqrt(scaled_sum / (double)(vec->length - 1u));
    return 1;
}

int top_vector_center_inplace(top_vector* vec) {
    size_t i;
    double mean_value;
    double centered_value;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (!top_vector_mean(vec, &mean_value)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        centered_value = vec->data[i] - mean_value;
        if (!isfinite(centered_value)) {
            return 0;
        }
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] -= mean_value;
    }

    return 1;
}

int top_vector_standardize_population_inplace(top_vector* vec) {
    size_t i;
    double mean_value;
    double stddev_value;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (!top_vector_mean(vec, &mean_value)) {
        return 0;
    }

    if (!top_vector_stddev_population(vec, &stddev_value)) {
        return 0;
    }

    if (stddev_value == 0.0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if ((signbit(vec->data[i]) != 0) != (signbit(mean_value) != 0)) {
            vec->data[i] = (vec->data[i] / stddev_value) -
                           (mean_value / stddev_value);
        } else {
            vec->data[i] = (vec->data[i] - mean_value) / stddev_value;
        }
    }

    return 1;
}

int top_vector_standardize_sample_inplace(top_vector* vec) {
    size_t i;
    double mean_value;
    double stddev_value;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length < 2) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (!top_vector_mean(vec, &mean_value)) {
        return 0;
    }

    if (!top_vector_stddev_sample(vec, &stddev_value)) {
        return 0;
    }

    if (stddev_value == 0.0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if ((signbit(vec->data[i]) != 0) != (signbit(mean_value) != 0)) {
            vec->data[i] = (vec->data[i] / stddev_value) -
                           (mean_value / stddev_value);
        } else {
            vec->data[i] = (vec->data[i] - mean_value) / stddev_value;
        }
    }

    return 1;
}

int top_vector_minmax_scale_inplace(top_vector* vec) {
    size_t i;
    double min_value;
    double max_value;
    double range_value;
    double scale;
    double scaled_min;
    double scaled_max;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (!top_vector_min(vec, &min_value)) {
        return 0;
    }

    if (!top_vector_max(vec, &max_value)) {
        return 0;
    }

    if ((signbit(min_value) != 0) != (signbit(max_value) != 0)) {
        scale = (fabs(min_value) > fabs(max_value)) ?
                fabs(min_value) : fabs(max_value);
        if (scale == 0.0) {
            return 0;
        }

        scaled_min = min_value / scale;
        scaled_max = max_value / scale;
        range_value = scaled_max - scaled_min;

        for (i = 0; i < vec->length; ++i) {
            vec->data[i] = ((vec->data[i] / scale) - scaled_min) /
                           range_value;
        }
        return 1;
    }

    range_value = max_value - min_value;
    if (range_value == 0.0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = (vec->data[i] - min_value) / range_value;
    }

    return 1;
}

int top_vector_clip_inplace(top_vector* vec, double lower, double upper) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (!(lower <= upper)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < lower) {
            vec->data[i] = lower;
        } else if (vec->data[i] > upper) {
            vec->data[i] = upper;
        }
    }

    return 1;
}

int top_vector_all_finite(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (!isfinite(vec->data[i])) {
            return 0;
        }
    }

    return 1;
}

int top_vector_any_nan(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (isnan(vec->data[i])) {
            return 1;
        }
    }

    return 0;
}

int top_vector_any_inf(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (isinf(vec->data[i])) {
            return 1;
        }
    }

    return 0;
}

int top_vector_is_all_zero(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] != 0.0) {
            return 0;
        }
    }

    return 1;
}

int top_vector_equal_tol(const top_vector* a, const top_vector* b, double abs_tol) {
    size_t i;
    double diff_value;

    if (!(abs_tol >= 0.0)) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    for (i = 0; i < a->length; ++i) {
        if (!isfinite(a->data[i]) || !isfinite(b->data[i])) {
            return 0;
        }

        diff_value = fabs(a->data[i] - b->data[i]);
        if (diff_value > abs_tol) {
            return 0;
        }
    }

    return 1;
}

int top_vector_count_nonzero(const top_vector* vec, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] != 0.0) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_count_zero(const top_vector* vec, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] == 0.0) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_sparsity(const top_vector* vec, double* out_value) {
    size_t zero_count;
    size_t vec_bytes;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_count_zero(vec, &zero_count)) {
        return 0;
    }

    *out_value = (double)zero_count / (double)vec->length;
    return 1;
}

int top_vector_density(const top_vector* vec, double* out_value) {
    size_t nonzero_count;
    size_t vec_bytes;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_count_nonzero(vec, &nonzero_count)) {
        return 0;
    }

    *out_value = (double)nonzero_count / (double)vec->length;
    return 1;
}

int top_vector_is_nonnegative(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            return 0;
        }
    }

    return 1;
}

int top_vector_count_positive(const top_vector* vec, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] > 0.0) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_count_negative(const top_vector* vec, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_has_positive(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] > 0.0) {
            return 1;
        }
    }

    return 0;
}

int top_vector_has_negative(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            return 1;
        }
    }

    return 0;
}

int top_vector_has_mixed_signs(const top_vector* vec) {
    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    return top_vector_has_positive(vec) && top_vector_has_negative(vec);
}
int top_vector_abs_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            vec->data[i] = -vec->data[i];
        }
    }

    return 1;
}

int top_vector_sign_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] > 0.0) {
            vec->data[i] = 1.0;
        } else if (vec->data[i] < 0.0) {
            vec->data[i] = -1.0;
        } else {
            vec->data[i] = 0.0;
        }
    }

    return 1;
}

int top_vector_threshold_binary_inplace(top_vector* vec, double threshold) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] >= threshold) {
            vec->data[i] = 1.0;
        } else {
            vec->data[i] = 0.0;
        }
    }

    return 1;
}

int top_vector_lower_bound_inplace(top_vector* vec, double lower_bound) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < lower_bound) {
            vec->data[i] = lower_bound;
        }
    }

    return 1;
}

int top_vector_upper_bound_inplace(top_vector* vec, double upper_bound) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] > upper_bound) {
            vec->data[i] = upper_bound;
        }
    }

    return 1;
}

int top_vector_swap_elements(top_vector* vec, size_t index_a, size_t index_b) {
    double temp_value;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (index_a >= vec->length || index_b >= vec->length) {
        return 0;
    }

    if (index_a == index_b) {
        return 1;
    }

    temp_value = vec->data[index_a];
    vec->data[index_a] = vec->data[index_b];
    vec->data[index_b] = temp_value;

    return 1;
}

int top_vector_reverse_inplace(top_vector* vec) {
    size_t left;
    size_t right;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length < 2) {
        return 1;
    }

    left = 0;
    right = vec->length - 1;

    while (left < right) {
        if (!top_vector_swap_elements(vec, left, right)) {
            return 0;
        }

        ++left;
        --right;
    }

    return 1;
}

int top_vector_is_sorted_nondecreasing(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (vec->length < 2) {
        return 1;
    }

    for (i = 0; i + 1 < vec->length; ++i) {
        if (vec->data[i] > vec->data[i + 1]) {
            return 0;
        }
    }

    return 1;
}

static void top_vector_heap_sift(double* data, size_t root, size_t count) {
    while (root < count / 2) {
        size_t child = root * 2 + 1;
        double temp;
        if (child + 1 < count && data[child] < data[child + 1]) ++child;
        if (data[root] >= data[child]) break;
        temp = data[root]; data[root] = data[child]; data[child] = temp;
        root = child;
    }
}

static void top_vector_heap_sort(double* data, size_t count) {
    size_t i;
    for (i = count / 2; i > 0; --i) top_vector_heap_sift(data, i - 1, count);
    for (i = count; i > 1; --i) {
        double temp = data[0]; data[0] = data[i - 1]; data[i - 1] = temp;
        top_vector_heap_sift(data, 0, i - 1);
    }
}

int top_vector_sort_ascending_inplace(top_vector* vec) {
    if (!top_vector_all_finite(vec)) return 0;
    top_vector_heap_sort(vec->data, vec->length);
    return 1;
}

int top_vector_sort_descending_inplace(top_vector* vec) {
    if (!top_vector_sort_ascending_inplace(vec)) return 0;
    return top_vector_reverse_inplace(vec);
}
int top_vector_relu_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            vec->data[i] = 0.0;
        }
    }

    return 1;
}

int top_vector_leaky_relu_inplace(top_vector* vec, double negative_slope) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (negative_slope < 0.0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            vec->data[i] *= negative_slope;
        }
    }

    return 1;
}

int top_vector_sigmoid_inplace(top_vector* vec) {
    size_t i;
    double x_value;
    double exp_value;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        x_value = vec->data[i];

        if (x_value >= 0.0) {
            exp_value = exp(-x_value);
            vec->data[i] = 1.0 / (1.0 + exp_value);
        } else {
            exp_value = exp(x_value);
            vec->data[i] = exp_value / (1.0 + exp_value);
        }
    }

    return 1;
}

int top_vector_tanh_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = tanh(vec->data[i]);
    }

    return 1;
}

int top_vector_step_inplace(top_vector* vec, double threshold) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] >= threshold) {
            vec->data[i] = 1.0;
        } else {
            vec->data[i] = 0.0;
        }
    }

    return 1;
}

int top_vector_exp_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = exp(vec->data[i]);
    }

    return 1;
}

int top_vector_log_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] <= 0.0) {
            return 0;
        }
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = log(vec->data[i]);
    }

    return 1;
}

int top_vector_sqrt_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            return 0;
        }
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = sqrt(vec->data[i]);
    }

    return 1;
}

int top_vector_square_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = vec->data[i] * vec->data[i];
    }

    return 1;
}

int top_vector_softmax_inplace(top_vector* vec) {
    size_t i;
    double max_value;
    double sum_value;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 1;
    }

    for (i = 0; i < vec->length; ++i) {
        if (!isfinite(vec->data[i])) {
            return 0;
        }
    }

    max_value = vec->data[0];
    for (i = 1; i < vec->length; ++i) {
        if (vec->data[i] > max_value) {
            max_value = vec->data[i];
        }
    }

    sum_value = 0.0;
    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = exp(vec->data[i] - max_value);
        sum_value += vec->data[i];
    }

    if (sum_value == 0.0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] /= sum_value;
    }

    return 1;
}

int top_vector_clip01_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            vec->data[i] = 0.0;
        } else if (vec->data[i] > 1.0) {
            vec->data[i] = 1.0;
        }
    }

    return 1;
}

int top_vector_normalize_sum_inplace(top_vector* vec) {
    size_t i;
    double scale;
    double scaled_value;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double next_sum;
    double normalized_sum;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec) || !top_vector_max_abs(vec, &scale)) {
        return 0;
    }

    if (scale == 0.0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        scaled_value = vec->data[i] / scale;
        next_sum = scaled_sum + scaled_value;

        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    normalized_sum = scaled_sum + compensation;
    if (normalized_sum == 0.0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = (vec->data[i] / scale) / normalized_sum;
    }

    return 1;
}

int top_vector_sum_to_one_tol(const top_vector* vec, double abs_tol) {
    size_t i;
    double scale;
    double scaled_value;
    double scaled_sum = 0.0;
    double compensation = 0.0;
    double next_sum;
    double normalized_sum;
    double sum_value;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (!(abs_tol >= 0.0)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (!top_vector_max_abs(vec, &scale)) {
        return 0;
    }

    if (scale == 0.0) {
        return (1.0 <= abs_tol);
    }

    for (i = 0; i < vec->length; ++i) {
        scaled_value = vec->data[i] / scale;
        next_sum = scaled_sum + scaled_value;

        if (fabs(scaled_sum) >= fabs(scaled_value)) {
            compensation += (scaled_sum - next_sum) + scaled_value;
        } else {
            compensation += (scaled_value - next_sum) + scaled_sum;
        }
        scaled_sum = next_sum;
    }

    normalized_sum = scaled_sum + compensation;
    sum_value = scale * normalized_sum;
    return (fabs(sum_value - 1.0) <= abs_tol);
}

int top_vector_is_probability_distribution(const top_vector* vec, double abs_tol) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (!(abs_tol >= 0.0)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < 0.0) {
            return 0;
        }
    }

    return top_vector_sum_to_one_tol(vec, abs_tol);
}

int top_vector_cumsum_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 1; i < vec->length; ++i) {
        vec->data[i] += vec->data[i - 1];
    }

    return 1;
}

int top_vector_cosine_similarity(const top_vector* a, const top_vector* b, double* out_value) {
    size_t i;
    size_t vector_bytes;
    double scale_a;
    double scale_b;
    double scaled_a;
    double scaled_b;
    double scaled_dot = 0.0;
    double scaled_squared_norm_a = 0.0;
    double scaled_squared_norm_b = 0.0;
    double similarity_value;

    if (out_value == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    vector_bytes = a->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, vector_bytes) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, vector_bytes)) {
        return 0;
    }

    if (a->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(a) || !top_vector_all_finite(b)) {
        return 0;
    }

    if (!top_vector_max_abs(a, &scale_a) ||
        !top_vector_max_abs(b, &scale_b)) {
        return 0;
    }

    if (scale_a == 0.0 || scale_b == 0.0) {
        return 0;
    }

    for (i = 0; i < a->length; ++i) {
        scaled_a = a->data[i] / scale_a;
        scaled_b = b->data[i] / scale_b;
        scaled_dot += scaled_a * scaled_b;
        scaled_squared_norm_a += scaled_a * scaled_a;
        scaled_squared_norm_b += scaled_b * scaled_b;
    }

    similarity_value = scaled_dot / sqrt(scaled_squared_norm_a);
    similarity_value /= sqrt(scaled_squared_norm_b);
    if (similarity_value > 1.0) {
        similarity_value = 1.0;
    } else if (similarity_value < -1.0) {
        similarity_value = -1.0;
    }

    *out_value = similarity_value;
    return 1;
}

int top_vector_cosine_distance(const top_vector* a, const top_vector* b, double* out_value) {
    double similarity_value;
    size_t vector_bytes;

    if (out_value == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    vector_bytes = a->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, vector_bytes) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, vector_bytes)) {
        return 0;
    }

    if (!top_vector_cosine_similarity(a, b, &similarity_value)) {
        return 0;
    }

    *out_value = 1.0 - similarity_value;
    return 1;
}

int top_vector_mae(const top_vector* a, const top_vector* b, double* out_value) {
    size_t i;
    size_t vector_bytes;
    double abs_a;
    double abs_b;
    double diff_scale;
    double diff_scaled;
    double sum_scale = 0.0;
    double sum_scaled = 0.0;

    if (out_value == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    vector_bytes = a->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, vector_bytes) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, vector_bytes)) {
        return 0;
    }

    if (a->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(a) || !top_vector_all_finite(b)) {
        return 0;
    }

    for (i = 0; i < a->length; ++i) {
        abs_a = fabs(a->data[i]);
        abs_b = fabs(b->data[i]);

        if ((signbit(a->data[i]) != 0) != (signbit(b->data[i]) != 0)) {
            diff_scale = (abs_a > abs_b) ? abs_a : abs_b;
            if (diff_scale == 0.0) {
                continue;
            }
            diff_scaled = (abs_a / diff_scale) + (abs_b / diff_scale);
        } else {
            diff_scale = fabs(a->data[i] - b->data[i]);
            if (diff_scale == 0.0) {
                continue;
            }
            diff_scaled = 1.0;
        }

        if (diff_scale > sum_scale) {
            sum_scaled = sum_scaled * (sum_scale / diff_scale) + diff_scaled;
            sum_scale = diff_scale;
        } else {
            sum_scaled += diff_scaled * (diff_scale / sum_scale);
        }
    }

    *out_value = sum_scale * (sum_scaled / (double)a->length);
    return 1;
}

int top_vector_mse(const top_vector* a, const top_vector* b, double* out_value) {
    size_t i;
    size_t vector_bytes;
    double abs_a;
    double abs_b;
    double diff_scale;
    double scaled_diff;
    double scale_ratio;
    double sum_scale = 0.0;
    double scaled_sum = 0.0;
    double scaled_mean;

    if (out_value == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    vector_bytes = a->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, vector_bytes) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, vector_bytes)) {
        return 0;
    }

    if (a->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(a) || !top_vector_all_finite(b)) {
        return 0;
    }

    for (i = 0; i < a->length; ++i) {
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

    scaled_mean = scaled_sum / (double)a->length;
    *out_value = sum_scale * (sum_scale * scaled_mean);
    return 1;
}

int top_vector_rmse(const top_vector* a, const top_vector* b, double* out_value) {
    size_t i;
    size_t vector_bytes;
    double abs_a;
    double abs_b;
    double diff_scale;
    double scaled_diff;
    double scale_ratio;
    double sum_scale = 0.0;
    double scaled_sum = 0.0;

    if (out_value == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    vector_bytes = a->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, vector_bytes) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, vector_bytes)) {
        return 0;
    }

    if (a->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(a) || !top_vector_all_finite(b)) {
        return 0;
    }

    for (i = 0; i < a->length; ++i) {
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

    *out_value = sum_scale * sqrt(scaled_sum / (double)a->length);
    return 1;
}

int top_vector_is_binary(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] != 0.0 && vec->data[i] != 1.0) {
            return 0;
        }
    }

    return 1;
}

int top_vector_make_one_hot(top_vector* vec, size_t hot_index) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (hot_index >= vec->length) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = 0.0;
    }

    vec->data[hot_index] = 1.0;
    return 1;
}

int top_vector_is_one_hot(const top_vector* vec) {
    size_t i;
    size_t ones_count = 0;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_is_binary(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] == 1.0) {
            ++ones_count;
        }
    }

    return (ones_count == 1);
}

int top_vector_class_index(const top_vector* vec, size_t* out_index) {
    size_t i;
    size_t vec_bytes;

    if (vec == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (!top_vector_is_one_hot(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] == 1.0) {
            *out_index = i;
            return 1;
        }
    }

    return 0;
}

int top_vector_one_hot_from_argmax_inplace(top_vector* vec) {
    size_t max_index;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (!top_vector_argmax(vec, &max_index)) {
        return 0;
    }

    return top_vector_make_one_hot(vec, max_index);
}

int top_vector_count_above(const top_vector* vec, double threshold, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] > threshold) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_count_below(const top_vector* vec, double threshold, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] < threshold) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_fraction_above(const top_vector* vec, double threshold, double* out_value) {
    size_t count_value;
    size_t vec_bytes;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_count_above(vec, threshold, &count_value)) {
        return 0;
    }

    *out_value = (double)count_value / (double)vec->length;
    return 1;
}

int top_vector_fraction_below(const top_vector* vec, double threshold, double* out_value) {
    size_t count_value;
    size_t vec_bytes;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_count_below(vec, threshold, &count_value)) {
        return 0;
    }

    *out_value = (double)count_value / (double)vec->length;
    return 1;
}

int top_vector_count_equal_tol(const top_vector* vec, double target, double abs_tol, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (!(abs_tol >= 0.0)) {
        return 0;
    }

    if (!isfinite(target)) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (fabs(vec->data[i] - target) <= abs_tol) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_contains_exact(const top_vector* vec, double target) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] == target) {
            return 1;
        }
    }

    return 0;
}

int top_vector_contains_tol(const top_vector* vec, double target, double abs_tol) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (!(abs_tol >= 0.0)) {
        return 0;
    }

    if (!isfinite(target)) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (fabs(vec->data[i] - target) <= abs_tol) {
            return 1;
        }
    }

    return 0;
}

int top_vector_first_index_of(const top_vector* vec, double target, size_t* out_index) {
    size_t i;
    size_t vec_bytes;

    if (vec == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] == target) {
            *out_index = i;
            return 1;
        }
    }

    return 0;
}

int top_vector_first_index_of_tol(const top_vector* vec, double target, double abs_tol, size_t* out_index) {
    size_t i;
    size_t vec_bytes;

    if (vec == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!(abs_tol >= 0.0)) {
        return 0;
    }

    if (!isfinite(target)) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (fabs(vec->data[i] - target) <= abs_tol) {
            *out_index = i;
            return 1;
        }
    }

    return 0;
}

int top_vector_all_equal(const top_vector* vec) {
    size_t i;
    double first_value;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length < 2) {
        return 1;
    }

    first_value = vec->data[0];

    for (i = 1; i < vec->length; ++i) {
        if (vec->data[i] != first_value) {
            return 0;
        }
    }

    return 1;
}

int top_vector_count_exact(const top_vector* vec, double target, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (vec->data[i] == target) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_last_index_of(const top_vector* vec, double target, size_t* out_index) {
    size_t i;
    size_t vec_bytes;

    if (vec == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    for (i = vec->length; i > 0; --i) {
        if (vec->data[i - 1] == target) {
            *out_index = i - 1;
            return 1;
        }
    }

    return 0;
}

int top_vector_last_index_of_tol(const top_vector* vec, double target, double abs_tol, size_t* out_index) {
    size_t i;
    size_t vec_bytes;

    if (vec == NULL || out_index == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_index, sizeof(*out_index),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!(abs_tol >= 0.0)) {
        return 0;
    }

    if (!isfinite(target)) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    for (i = vec->length; i > 0; --i) {
        if (fabs(vec->data[i - 1] - target) <= abs_tol) {
            *out_index = i - 1;
            return 1;
        }
    }

    return 0;
}

/* -1 is invalid input or allocation failure, 0 unique, 1 duplicate. */
static int top_vector_duplicate_result(const top_vector* vec) {
    double* scratch;
    size_t i;
    int duplicate = 0;
    if (!top_vector_all_finite(vec)) return -1;
    if (vec->length < 2) return 0;
    scratch = (double*)malloc(vec->length * sizeof(double));
    if (scratch == NULL) return -1;
    memcpy(scratch, vec->data, vec->length * sizeof(double));
    top_vector_heap_sort(scratch, vec->length);
    for (i = 1; i < vec->length; ++i) if (scratch[i] == scratch[i - 1]) { duplicate = 1; break; }
    free(scratch);
    return duplicate;
}

int top_vector_any_duplicates_exact(const top_vector* vec) {
    return top_vector_duplicate_result(vec) == 1;
}

int top_vector_all_unique_exact(const top_vector* vec) {
    return top_vector_duplicate_result(vec) == 0;
}

int top_vector_is_sorted_nonincreasing(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (vec->length < 2) {
        return 1;
    }

    for (i = 0; i + 1 < vec->length; ++i) {
        if (vec->data[i] < vec->data[i + 1]) {
            return 0;
        }
    }

    return 1;
}

int top_vector_is_strictly_increasing(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (vec->length < 2) {
        return 1;
    }

    for (i = 0; i + 1 < vec->length; ++i) {
        if (vec->data[i] >= vec->data[i + 1]) {
            return 0;
        }
    }

    return 1;
}

int top_vector_is_strictly_decreasing(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_all_finite(vec)) {
        return 0;
    }

    if (vec->length < 2) {
        return 1;
    }

    for (i = 0; i + 1 < vec->length; ++i) {
        if (vec->data[i] <= vec->data[i + 1]) {
            return 0;
        }
    }

    return 1;
}

int top_vector_is_monotonic(const top_vector* vec) {
    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    return top_vector_is_sorted_nondecreasing(vec) ||
           top_vector_is_sorted_nonincreasing(vec);
}

int top_vector_has_adjacent_equal(const top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length < 2) {
        return 0;
    }

    for (i = 0; i + 1 < vec->length; ++i) {
        if (vec->data[i] == vec->data[i + 1]) {
            return 1;
        }
    }

    return 0;
}

int top_vector_count_nan(const top_vector* vec, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (isnan(vec->data[i])) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_count_inf(const top_vector* vec, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (isinf(vec->data[i])) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_count_nonfinite(const top_vector* vec, size_t* out_count) {
    size_t i;
    size_t count_value = 0;
    size_t vec_bytes;

    if (vec == NULL || out_count == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_count, sizeof(*out_count),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (!isfinite(vec->data[i])) {
            ++count_value;
        }
    }

    *out_count = count_value;
    return 1;
}

int top_vector_replace_nan_inplace(top_vector* vec, double replacement) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (!isfinite(replacement)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (isnan(vec->data[i])) {
            vec->data[i] = replacement;
        }
    }

    return 1;
}

int top_vector_replace_nonfinite_inplace(top_vector* vec, double replacement) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (!isfinite(replacement)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        if (!isfinite(vec->data[i])) {
            vec->data[i] = replacement;
        }
    }

    return 1;
}

int top_vector_l2_norm_squared(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double accumulator = 0.0;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        accumulator += vec->data[i] * vec->data[i];
    }

    *out_value = accumulator;
    return 1;
}

int top_vector_l2_norm(const top_vector* vec, double* out_value) {
    size_t i;
    size_t vec_bytes;
    double norm_value = 0.0;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        norm_value = hypot(norm_value, vec->data[i]);
    }

    *out_value = norm_value;
    return 1;
}

int top_vector_normalize_l2_inplace(top_vector* vec) {
    size_t i;
    double scale;
    double scaled_norm = 0.0;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 0;
    }

    if (!top_vector_all_finite(vec) || !top_vector_max_abs(vec, &scale)) {
        return 0;
    }

    if (scale == 0.0) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        scaled_norm = hypot(scaled_norm, vec->data[i] / scale);
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = (vec->data[i] / scale) / scaled_norm;
    }

    return 1;
}

int top_vector_distance_squared(const top_vector* a, const top_vector* b, double* out_value) {
    size_t i;
    size_t vector_bytes;
    double diff;
    double accumulator = 0.0;

    if (out_value == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    vector_bytes = a->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, vector_bytes) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, vector_bytes)) {
        return 0;
    }

    for (i = 0; i < a->length; ++i) {
        diff = a->data[i] - b->data[i];
        accumulator += diff * diff;
    }

    *out_value = accumulator;
    return 1;
}

int top_vector_distance_l2(const top_vector* a, const top_vector* b, double* out_value) {
    size_t i;
    size_t vector_bytes;
    double diff;
    double distance_value = 0.0;

    if (out_value == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(a, b)) {
        return 0;
    }

    vector_bytes = a->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a, sizeof(*a)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         a->data, vector_bytes) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b, sizeof(*b)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         b->data, vector_bytes)) {
        return 0;
    }

    for (i = 0; i < a->length; ++i) {
        diff = a->data[i] - b->data[i];
        distance_value = hypot(distance_value, diff);
    }

    *out_value = distance_value;
    return 1;
}

int top_vector_add_inplace(top_vector* vec, const top_vector* rhs) {
    size_t i;

    if (vec == NULL || rhs == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(vec, rhs) ||
        !top_vector_binary_storage_safe(vec, rhs, 1)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] += rhs->data[i];
    }

    return 1;
}

int top_vector_sub_inplace(top_vector* vec, const top_vector* rhs) {
    size_t i;

    if (vec == NULL || rhs == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(vec, rhs) ||
        !top_vector_binary_storage_safe(vec, rhs, 1)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] -= rhs->data[i];
    }

    return 1;
}

int top_vector_axpy(top_vector* y, double alpha, const top_vector* x) {
    size_t i;

    if (y == NULL || x == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(y, x) ||
        !top_vector_binary_storage_safe(y, x, 1)) {
        return 0;
    }

    for (i = 0; i < y->length; ++i) {
        y->data[i] += alpha * x->data[i];
    }

    return 1;
}

int top_vector_hadamard_inplace(top_vector* vec, const top_vector* rhs) {
    size_t i;

    if (vec == NULL || rhs == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(vec, rhs) ||
        !top_vector_binary_storage_safe(vec, rhs, 1)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] *= rhs->data[i];
    }

    return 1;
}

int top_vector_negate_inplace(top_vector* vec) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = -vec->data[i];
    }

    return 1;
}

void top_vector_destroy(top_vector* vec) {
    if (vec == NULL) {
        return;
    }

    if (vec->data != NULL) {
        free(vec->data);
    }

    top_vector_set_empty(vec);
}

int top_vector_fill(top_vector* vec, double value) {
    size_t i;

    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (vec->length == 0) {
        return 1;
    }

    for (i = 0; i < vec->length; ++i) {
        vec->data[i] = value;
    }

    return 1;
}

int top_vector_copy(top_vector* dst, const top_vector* src) {

    if (dst == NULL || src == NULL) {
        return 0;
    }

    if (!top_vector_same_shape(dst, src)) {
        return 0;
    }

    if (!top_vector_binary_storage_safe(dst, src, 2)) return 0;

    if (src->length == 0) {
        return 1;
    }

    memmove(dst->data, src->data, src->length * sizeof(double));

    return 1;
}

int top_vector_set(top_vector* vec, size_t index, double value) {
    if (vec == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    if (index >= vec->length) {
        return 0;
    }

    vec->data[index] = value;
    return 1;
}

int top_vector_get(const top_vector* vec, size_t index, double* out_value) {
    size_t vec_bytes;

    if (vec == NULL || out_value == NULL) {
        return 0;
    }

    if (!top_vector_is_valid(vec)) {
        return 0;
    }

    vec_bytes = vec->length * sizeof(double);
    if (top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec, sizeof(*vec)) ||
        top_vector_memory_ranges_overlap(out_value, sizeof(*out_value),
                                         vec->data, vec_bytes)) {
        return 0;
    }

    if (index >= vec->length) {
        return 0;
    }

    *out_value = vec->data[index];
    return 1;
}
