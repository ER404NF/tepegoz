#ifndef TOP_VECTOR_H
#define TOP_VECTOR_H

#include <stddef.h>

/*
 * TEPEGOZ 1D numeric container.
 *
 * Valid empty state:
 *   length == 0
 *   data   == NULL
 *
 * Valid non-empty state:
 *   length > 0
 *   data   != NULL
 *   data's complete owned byte range does not overlap this metadata object
 *
 * Any other combination is invalid.
 */
typedef struct top_vector {
    size_t length;
    double* data;
} top_vector;

/* Binary policy: copy has memmove semantics; arithmetic allows exact data
 * aliases but rejects shifted overlap. Swapping distinct owners requires
 * disjoint data. Metadata/data cross-overlap is rejected. Borrowed views must
 * not be destroyed as owners. Ordering/sorting/duplicate predicates require
 * finite inputs; failure returns 0. Sort is in-place O(n log n) heapsort.
 * Duplicate checks use an O(n) scratch copy and O(n log n) work; both duplicate
 * and unique predicates return 0 on invalid input/allocation failure. */

/*
 * Reset the vector to the deterministic empty state.
 */
void top_vector_set_empty(top_vector* vec);

/*
 * Returns 1 if the vector is valid according to the TEPEGOZ contract,
 * including representable allocation size and disjoint metadata/data ranges;
 * otherwise returns 0.
 */
int top_vector_is_valid(const top_vector* vec);

/*
 * Returns 1 if both vectors are valid and have the same shape.
 * For top_vector, "same shape" means equal length.
 */
int top_vector_same_shape(const top_vector* a, const top_vector* b);

/*
 * Returns 1 if both vectors are valid, have the same shape,
 * and all corresponding elements are equal. Otherwise returns 0.
 */
int top_vector_equal(const top_vector* a, const top_vector* b);

/*
 * Allocate storage for a vector of the given length.
 * vec must own no allocation on entry. A byte-size overflow is rejected and
 * leaves every non-NULL destination in the exact empty state.
 * Returns 1 on success, 0 on failure.
 */
int top_vector_create(top_vector* vec, size_t length);

/*
 * Resize the vector while preserving the overlapping prefix.
 *
 * Rules:
 * - if new_length == current length: success, no change
 * - if new_length == 0: vector becomes valid empty state
 * - if growing: old values are preserved, new slots become 0.0
 * - if shrinking: prefix is preserved up to new_length
 * - byte-size overflow or allocation failure leaves the original vector intact
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_resize(top_vector* vec, size_t new_length);

/*
 * Create an owned copy of src inside dst.
 *
 * Rules:
 * - src must be valid
 * - dst must be valid and may be empty or already allocated
 * - exact self-clone is a successful no-op
 * - distinct dst/src object and owned-data byte ranges must not overlap
 * - on success, dst becomes an independent copy of src
 * - validation or overlap failure leaves dst and src unchanged; allocation or
 *   copy failure after replacement begins leaves dst in valid empty state
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_clone(top_vector* dst, const top_vector* src);

/*
 * Swap the full owned state of two vectors in O(1) time.
 *
 * Rules:
 * - both vectors must be valid
 * - after swap, both vectors remain valid
 * - data ownership is exchanged, not copied
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_swap(top_vector* a, top_vector* b);

/*
 * Compute the dot product of two vectors.
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either vector object or its complete data range
 * - validation or overlap failure leaves both inputs and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_dot(const top_vector* a, const top_vector* b, double* out_value);

/*
 * Compute the sum of all vector elements.
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector sum is 0.0
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_sum(const top_vector* vec, double* out_value);

/*
 * Scale every element of the vector in place.
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_scale(top_vector* vec, double factor);

/*
 * Shift every element of the vector in place:
 *   vec[i] = vec[i] + shift
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_shift_inplace(top_vector* vec, double shift);

/*
 * Set every element of the vector to 0.0.
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_zero(top_vector* vec);

/*
 * Compute the arithmetic mean of the vector.
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - finite inputs use an online update that avoids avoidable sum overflow
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_mean(const top_vector* vec, double* out_value);

/*
 * Compute the L1 norm of the vector:
 *   sum_i |vec[i]|
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector L1 norm is 0.0
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_l1_norm(const top_vector* vec, double* out_value);

/*
 * Compute the maximum absolute value in the vector.
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_max_abs(const top_vector* vec, double* out_value);

/*
 * Find the index of the first maximum absolute value.
 *
 * Rules:
 * - vec must be valid
 * - out_index must be non-NULL
 * - out_index must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_index unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_argmax_abs(const top_vector* vec, size_t* out_index);

/*
 * Compute the minimum element value.
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_min(const top_vector* vec, double* out_value);

/*
 * Compute the maximum element value.
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_max(const top_vector* vec, double* out_value);

/*
 * Find the index of the first minimum element value.
 *
 * Rules:
 * - vec must be valid
 * - out_index must be non-NULL
 * - out_index must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_index unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_argmin(const top_vector* vec, size_t* out_index);

/*
 * Find the index of the first maximum element value.
 *
 * Rules:
 * - vec must be valid
 * - out_index must be non-NULL
 * - out_index must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_index unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_argmax(const top_vector* vec, size_t* out_index);

/*
 * Compute the value range:
 *   max(vec) - min(vec)
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_range(const top_vector* vec, double* out_value);

/*
 * Compute the population variance:
 *   (1 / n) * sum_i (vec[i] - mean)^2
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - finite inputs use scaled deviations to avoid avoidable square-sum overflow
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_variance_population(const top_vector* vec, double* out_value);

/*
 * Compute the population standard deviation:
 *   sqrt(variance_population)
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - finite inputs use scaled deviations without materializing variance
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_stddev_population(const top_vector* vec, double* out_value);

/*
 * Compute the sample variance:
 *   (1 / (n - 1)) * sum_i (vec[i] - mean)^2
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - length must be at least 2
 * - finite inputs use scaled deviations to avoid avoidable square-sum overflow
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_variance_sample(const top_vector* vec, double* out_value);

/*
 * Compute the sample standard deviation:
 *   sqrt(variance_sample)
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - length must be at least 2
 * - finite inputs use scaled deviations without materializing variance
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_stddev_sample(const top_vector* vec, double* out_value);

/*
 * Center the vector in place by subtracting its mean:
 *   vec[i] = vec[i] - mean(vec)
 *
 * Rules:
 * - vec must be valid
 * - empty vector is rejected
 * - all inputs and centered outputs must be finite
 * - rejection leaves vec unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_center_inplace(top_vector* vec);

/*
 * Standardize the vector in place using population statistics:
 *   vec[i] = (vec[i] - mean(vec)) / stddev_population(vec)
 *
 * Rules:
 * - vec must be valid
 * - empty vector is rejected
 * - all elements must be finite
 * - zero standard deviation is rejected
 * - opposite-sign finite deviations are divided before subtraction
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_standardize_population_inplace(top_vector* vec);

/*
 * Standardize the vector in place using sample statistics:
 *   vec[i] = (vec[i] - mean(vec)) / stddev_sample(vec)
 *
 * Rules:
 * - vec must be valid
 * - length must be at least 2
 * - all elements must be finite
 * - zero standard deviation is rejected
 * - opposite-sign finite deviations are divided before subtraction
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_standardize_sample_inplace(top_vector* vec);

/*
 * Min-max scale the vector in place into [0, 1]:
 *   vec[i] = (vec[i] - min(vec)) / (max(vec) - min(vec))
 *
 * Rules:
 * - vec must be valid
 * - empty vector is rejected
 * - all elements must be finite
 * - zero range is rejected
 * - finite ranges crossing zero are scaled before endpoint subtraction
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_minmax_scale_inplace(top_vector* vec);

/*
 * Clip every element into the closed interval [lower, upper].
 *
 * Rules:
 * - vec must be valid
 * - lower must be <= upper
 * - NaN bounds are rejected
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_clip_inplace(top_vector* vec, double lower, double upper);

/*
 * Returns 1 if every element is finite (not NaN, not +/-Inf).
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 1
 *
 * Returns 1 when all values are finite, otherwise 0.
 */
int top_vector_all_finite(const top_vector* vec);

/*
 * Returns 1 if at least one element is NaN.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 0
 *
 * Returns 1 when any value is NaN, otherwise 0.
 */
int top_vector_any_nan(const top_vector* vec);

/*
 * Returns 1 if at least one element is +Inf or -Inf.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 0
 *
 * Returns 1 when any value is infinite, otherwise 0.
 */
int top_vector_any_inf(const top_vector* vec);

/*
 * Returns 1 if every element is exactly 0.0.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 1
 *
 * Returns 1 when all values are exactly zero, otherwise 0.
 */
int top_vector_is_all_zero(const top_vector* vec);

/*
 * Returns 1 if both vectors are valid, have the same shape,
 * abs_tol >= 0, and all corresponding finite elements satisfy:
 *   |a[i] - b[i]| <= abs_tol
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - abs_tol must be >= 0
 * - NaN tolerance is rejected
 * - non-finite values cause rejection
 *
 * Returns 1 on elementwise tolerance match, otherwise 0.
 */
int top_vector_equal_tol(const top_vector* a, const top_vector* b, double abs_tol);

/*
 * Count the number of nonzero elements.
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_nonzero(const top_vector* vec, size_t* out_count);

/*
 * Count the number of zero elements.
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_zero(const top_vector* vec, size_t* out_count);

/*
 * Compute the sparsity ratio:
 *   zero_count / length
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_sparsity(const top_vector* vec, double* out_value);

/*
 * Compute the density ratio:
 *   nonzero_count / length
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_density(const top_vector* vec, double* out_value);

/*
 * Returns 1 if every element is >= 0.0.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 1
 *
 * Returns 1 when all values are nonnegative, otherwise 0.
 */
int top_vector_is_nonnegative(const top_vector* vec);

/*
 * Count the number of strictly positive elements.
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_positive(const top_vector* vec, size_t* out_count);

/*
 * Count the number of strictly negative elements.
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_negative(const top_vector* vec, size_t* out_count);

/*
 * Returns 1 if the vector contains at least one strictly positive element.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 0
 *
 * Returns 1 when any value is > 0.0, otherwise 0.
 */
int top_vector_has_positive(const top_vector* vec);

/*
 * Returns 1 if the vector contains at least one strictly negative element.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 0
 *
 * Returns 1 when any value is < 0.0, otherwise 0.
 */
int top_vector_has_negative(const top_vector* vec);

/*
 * Returns 1 if the vector contains both a strictly positive
 * and a strictly negative element.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 0
 *
 * Returns 1 when both signs are present, otherwise 0.
 */
int top_vector_has_mixed_signs(const top_vector* vec);
/*
 * Replace every element with its absolute value:
 *   vec[i] = |vec[i]|
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_abs_inplace(top_vector* vec);

/*
 * Replace every element with its sign:
 *   vec[i] =  1.0  if vec[i] > 0
 *   vec[i] = -1.0  if vec[i] < 0
 *   vec[i] =  0.0  if vec[i] == 0
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_sign_inplace(top_vector* vec);

/*
 * Apply binary thresholding in place:
 *   vec[i] = 1.0 if vec[i] >= threshold
 *   vec[i] = 0.0 otherwise
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_threshold_binary_inplace(top_vector* vec, double threshold);

/*
 * Apply a lower bound in place:
 *   if vec[i] < lower_bound, set vec[i] = lower_bound
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_lower_bound_inplace(top_vector* vec, double lower_bound);

/*
 * Apply an upper bound in place:
 *   if vec[i] > upper_bound, set vec[i] = upper_bound
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_upper_bound_inplace(top_vector* vec, double upper_bound);

/*
 * Swap two elements in place.
 *
 * Rules:
 * - vec must be valid
 * - both indices must be in range
 * - swapping the same index is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_swap_elements(top_vector* vec, size_t index_a, size_t index_b);

/*
 * Reverse the vector in place.
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_reverse_inplace(top_vector* vec);

/*
 * Returns 1 if the vector is sorted in nondecreasing order:
 *   vec[i] <= vec[i + 1]
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector returns 1
 *
 * Returns 1 when sorted, otherwise 0.
 */
int top_vector_is_sorted_nondecreasing(const top_vector* vec);

/*
 * Sort the vector in ascending order in place.
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_sort_ascending_inplace(top_vector* vec);

/*
 * Sort the vector in descending order in place.
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_sort_descending_inplace(top_vector* vec);
/*
 * Apply ReLU in place:
 *   vec[i] = max(0, vec[i])
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_relu_inplace(top_vector* vec);

/*
 * Apply Leaky ReLU in place:
 *   vec[i] = vec[i]               if vec[i] >= 0
 *   vec[i] = negative_slope*x     if vec[i] < 0
 *
 * Rules:
 * - vec must be valid
 * - negative_slope must be >= 0
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_leaky_relu_inplace(top_vector* vec, double negative_slope);

/*
 * Apply sigmoid in place:
 *   vec[i] = 1 / (1 + exp(-vec[i]))
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_sigmoid_inplace(top_vector* vec);

/*
 * Apply tanh in place:
 *   vec[i] = tanh(vec[i])
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_tanh_inplace(top_vector* vec);

/*
 * Apply step thresholding in place:
 *   vec[i] = 1.0 if vec[i] >= threshold
 *   vec[i] = 0.0 otherwise
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_step_inplace(top_vector* vec, double threshold);
/*
 * Apply exponential in place:
 *   vec[i] = exp(vec[i])
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_exp_inplace(top_vector* vec);

/*
 * Apply natural logarithm in place:
 *   vec[i] = log(vec[i])
 *
 * Rules:
 * - vec must be valid
 * - every element must be strictly > 0.0
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_log_inplace(top_vector* vec);

/*
 * Apply square root in place:
 *   vec[i] = sqrt(vec[i])
 *
 * Rules:
 * - vec must be valid
 * - every element must be >= 0.0
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_sqrt_inplace(top_vector* vec);

/*
 * Apply squaring in place:
 *   vec[i] = vec[i] * vec[i]
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_square_inplace(top_vector* vec);

/*
 * Apply softmax in place using a numerically stable form.
 *
 * Rules:
 * - vec must be valid
 * - all elements must be finite
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_softmax_inplace(top_vector* vec);
/*
 * Clip every element into the closed interval [0, 1].
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_clip01_inplace(top_vector* vec);

/*
 * Normalize the vector by its arithmetic sum:
 *   vec[i] = vec[i] / sum(vec)
 *
 * Rules:
 * - vec must be valid
 * - empty vector is rejected
 * - all elements must be finite
 * - total sum must be nonzero
 * - scaled compensated summation avoids avoidable total overflow/cancellation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_normalize_sum_inplace(top_vector* vec);

/*
 * Returns 1 if the vector sum is within absolute tolerance of 1.0:
 *   |sum(vec) - 1.0| <= abs_tol
 *
 * Rules:
 * - vec must be valid
 * - abs_tol must be >= 0
 * - NaN tolerance is rejected
 * - all elements must be finite
 * - empty vector returns 0
 * - scaled compensated summation preserves finite cancellation residuals
 *
 * Returns 1 when the sum is within tolerance, otherwise 0.
 */
int top_vector_sum_to_one_tol(const top_vector* vec, double abs_tol);

/*
 * Returns 1 if the vector is a probability distribution:
 * - every element is finite
 * - every element is >= 0.0
 * - total sum is within abs_tol of 1.0
 *
 * Rules:
 * - vec must be valid
 * - abs_tol must be >= 0
 * - NaN tolerance is rejected
 * - empty vector returns 0
 *
 * Returns 1 when valid as a probability distribution, otherwise 0.
 */
int top_vector_is_probability_distribution(const top_vector* vec, double abs_tol);

/*
 * Replace the vector with its cumulative sum:
 *   vec[i] = vec[0] + vec[1] + ... + vec[i]
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_cumsum_inplace(top_vector* vec);
/*
 * Compute cosine similarity:
 *   dot(a, b) / (||a||_2 * ||b||_2)
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either vector object or complete data range
 * - empty vectors are rejected
 * - all elements must be finite
 * - zero-norm vectors are rejected
 * - scaling avoids avoidable intermediate overflow/underflow
 * - successful output is clamped to [-1.0, 1.0]
 * - validation or overlap failure leaves both vectors and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_cosine_similarity(const top_vector* a, const top_vector* b, double* out_value);

/*
 * Compute cosine distance:
 *   1.0 - cosine_similarity(a, b)
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either vector object or complete data range
 * - empty vectors are rejected
 * - all elements must be finite
 * - zero-norm vectors are rejected
 * - validation or overlap failure leaves both vectors and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_cosine_distance(const top_vector* a, const top_vector* b, double* out_value);

/*
 * Compute mean absolute error:
 *   (1 / n) * sum_i |a[i] - b[i]|
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either vector object or complete data range
 * - empty vectors are rejected
 * - all elements must be finite
 * - scaled difference accumulation avoids avoidable subtraction and sum overflow
 * - validation or overlap failure leaves both vectors and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_mae(const top_vector* a, const top_vector* b, double* out_value);

/*
 * Compute mean squared error:
 *   (1 / n) * sum_i (a[i] - b[i])^2
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either vector object or complete data range
 * - empty vectors are rejected
 * - all elements must be finite
 * - per-difference scaling avoids avoidable subtraction and square-sum overflow
 * - validation or overlap failure leaves both vectors and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_mse(const top_vector* a, const top_vector* b, double* out_value);

/*
 * Compute root mean squared error:
 *   sqrt(mse(a, b))
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either vector object or complete data range
 * - empty vectors are rejected
 * - all elements must be finite
 * - per-difference scaling avoids avoidable subtraction and square-sum overflow
 * - validation or overlap failure leaves both vectors and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_rmse(const top_vector* a, const top_vector* b, double* out_value);

/*
 * Returns 1 if every element is exactly either 0.0 or 1.0.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 1
 *
 * Returns 1 when all values are binary, otherwise 0.
 */
int top_vector_is_binary(const top_vector* vec);

/*
 * Overwrite the vector as a one-hot vector with a single hot index:
 *   vec[i] = 1.0 if i == hot_index
 *   vec[i] = 0.0 otherwise
 *
 * Rules:
 * - vec must be valid
 * - vec must be non-empty
 * - hot_index must be in range
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_make_one_hot(top_vector* vec, size_t hot_index);

/*
 * Returns 1 if the vector is one-hot:
 * - every element is exactly 0.0 or 1.0
 * - exactly one element is 1.0
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 0
 *
 * Returns 1 when the vector is one-hot, otherwise 0.
 */
int top_vector_is_one_hot(const top_vector* vec);

/*
 * Extract the class index from a one-hot vector.
 *
 * Rules:
 * - vec must be valid
 * - out_index must be non-NULL
 * - out_index must not overlap the vector object or its complete data range
 * - vec must be one-hot
 * - validation or overlap failure leaves vec and out_index unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_class_index(const top_vector* vec, size_t* out_index);

/*
 * Convert the vector into a one-hot vector by selecting the first
 * index of the maximum value.
 *
 * Rules:
 * - vec must be valid
 * - vec must be non-empty
 * - all elements must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_one_hot_from_argmax_inplace(top_vector* vec);

/*
 * Count the number of elements strictly greater than threshold.
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_above(const top_vector* vec, double threshold, size_t* out_count);

/*
 * Count the number of elements strictly less than threshold.
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_below(const top_vector* vec, double threshold, size_t* out_count);

/*
 * Compute the fraction of elements strictly greater than threshold:
 *   count_above / length
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_fraction_above(const top_vector* vec, double threshold, double* out_value);

/*
 * Compute the fraction of elements strictly less than threshold:
 *   count_below / length
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_fraction_below(const top_vector* vec, double threshold, double* out_value);

/*
 * Count the number of elements within absolute tolerance of target:
 *   |vec[i] - target| <= abs_tol
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - abs_tol must be >= 0
 * - target must be finite
 * - all vector elements must be finite
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_equal_tol(const top_vector* vec, double target, double abs_tol, size_t* out_count);

/*
 * Returns 1 if the vector contains at least one element exactly equal to target.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 0
 *
 * Returns 1 when found, otherwise 0.
 */
int top_vector_contains_exact(const top_vector* vec, double target);

/*
 * Returns 1 if the vector contains at least one element within absolute
 * tolerance of target:
 *   |vec[i] - target| <= abs_tol
 *
 * Rules:
 * - vec must be valid
 * - abs_tol must be >= 0
 * - NaN tolerance is rejected
 * - target must be finite
 * - all vector elements must be finite
 * - empty vector returns 0
 *
 * Returns 1 when found, otherwise 0.
 */
int top_vector_contains_tol(const top_vector* vec, double target, double abs_tol);

/*
 * Find the first index whose element is exactly equal to target.
 *
 * Rules:
 * - vec must be valid
 * - out_index must be non-NULL
 * - out_index must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation, overlap, or missing-target failure leaves vec and out_index unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_first_index_of(const top_vector* vec, double target, size_t* out_index);

/*
 * Find the first index whose element is within absolute tolerance of target:
 *   |vec[i] - target| <= abs_tol
 *
 * Rules:
 * - vec must be valid
 * - out_index must be non-NULL
 * - out_index must not overlap the vector object or its complete data range
 * - abs_tol must be >= 0
 * - NaN tolerance is rejected
 * - target must be finite
 * - all vector elements must be finite
 * - empty vector is rejected
 * - validation, overlap, or missing-target failure leaves vec and out_index unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_first_index_of_tol(const top_vector* vec, double target, double abs_tol, size_t* out_index);

/*
 * Returns 1 if all elements are exactly equal to each other.
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 1
 * - length-1 vector returns 1
 *
 * Returns 1 when all values are equal, otherwise 0.
 */
int top_vector_all_equal(const top_vector* vec);

/*
 * Count the number of elements exactly equal to target.
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_exact(const top_vector* vec, double target, size_t* out_count);

/*
 * Find the last index whose element is exactly equal to target.
 *
 * Rules:
 * - vec must be valid
 * - out_index must be non-NULL
 * - out_index must not overlap the vector object or its complete data range
 * - empty vector is rejected
 * - validation, overlap, or missing-target failure leaves vec and out_index unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_last_index_of(const top_vector* vec, double target, size_t* out_index);

/*
 * Find the last index whose element is within absolute tolerance of target:
 *   |vec[i] - target| <= abs_tol
 *
 * Rules:
 * - vec must be valid
 * - out_index must be non-NULL
 * - out_index must not overlap the vector object or its complete data range
 * - abs_tol must be >= 0
 * - NaN tolerance is rejected
 * - target must be finite
 * - all vector elements must be finite
 * - empty vector is rejected
 * - validation, overlap, or missing-target failure leaves vec and out_index unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_last_index_of_tol(const top_vector* vec, double target, double abs_tol, size_t* out_index);

/*
 * Returns 1 if at least one exact duplicate value exists in the vector.
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector returns 0
 * - length-1 vector returns 0
 *
 * Returns 1 when duplicates exist, otherwise 0.
 */
int top_vector_any_duplicates_exact(const top_vector* vec);

/*
 * Returns 1 if all values in the vector are pairwise unique.
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector returns 1
 * - length-1 vector returns 1
 *
 * Returns 1 when all values are unique, otherwise 0.
 */
int top_vector_all_unique_exact(const top_vector* vec);

/*
 * Returns 1 if the vector is sorted in nonincreasing order:
 *   vec[i] >= vec[i + 1]
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector returns 1
 *
 * Returns 1 when sorted, otherwise 0.
 */
int top_vector_is_sorted_nonincreasing(const top_vector* vec);

/*
 * Returns 1 if the vector is strictly increasing:
 *   vec[i] < vec[i + 1]
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector returns 1
 * - length-1 vector returns 1
 *
 * Returns 1 when strictly increasing, otherwise 0.
 */
int top_vector_is_strictly_increasing(const top_vector* vec);

/*
 * Returns 1 if the vector is strictly decreasing:
 *   vec[i] > vec[i + 1]
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector returns 1
 * - length-1 vector returns 1
 *
 * Returns 1 when strictly decreasing, otherwise 0.
 */
int top_vector_is_strictly_decreasing(const top_vector* vec);

/*
 * Returns 1 if the vector is monotonic:
 * - nondecreasing, or
 * - nonincreasing
 *
 * Rules:
 * - vec must be valid and contain only finite values
 * - empty vector returns 1
 *
 * Returns 1 when monotonic, otherwise 0.
 */
int top_vector_is_monotonic(const top_vector* vec);

/*
 * Returns 1 if the vector contains at least one pair of adjacent
 * equal elements:
 *   vec[i] == vec[i + 1]
 *
 * Rules:
 * - vec must be valid
 * - empty vector returns 0
 * - length-1 vector returns 0
 *
 * Returns 1 when an adjacent equal pair exists, otherwise 0.
 */
int top_vector_has_adjacent_equal(const top_vector* vec);

/*
 * Count the number of NaN elements.
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_nan(const top_vector* vec, size_t* out_count);

/*
 * Count the number of infinite elements (+Inf or -Inf).
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_inf(const top_vector* vec, size_t* out_count);

/*
 * Count the number of nonfinite elements (NaN or +/-Inf).
 *
 * Rules:
 * - vec must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the vector object or its complete data range
 * - empty vector count is 0
 * - validation or overlap failure leaves vec and out_count unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_count_nonfinite(const top_vector* vec, size_t* out_count);

/*
 * Replace every NaN element with the provided replacement value.
 *
 * Rules:
 * - vec must be valid
 * - replacement must be finite
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_replace_nan_inplace(top_vector* vec, double replacement);

/*
 * Replace every nonfinite element (NaN, +Inf, -Inf) with the provided
 * replacement value.
 *
 * Rules:
 * - vec must be valid
 * - replacement must be finite
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_replace_nonfinite_inplace(top_vector* vec, double replacement);


/*
 * Compute the squared L2 norm:
 *   sum_i vec[i]^2
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector result is 0.0
 * - accumulation avoids intermediate squaring overflow when the norm is finite
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_l2_norm_squared(const top_vector* vec, double* out_value);

/*
 * Compute the L2 norm:
 *   sqrt(sum_i vec[i]^2)
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - empty vector result is 0.0
 * - validation or overlap failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_l2_norm(const top_vector* vec, double* out_value);

/*
 * Normalize the vector in place using the L2 norm:
 *   vec = vec / ||vec||_2
 *
 * Rules:
 * - vec must be valid
 * - empty vector is rejected
 * - zero-norm vector is rejected
 * - all elements must be finite
 * - maximum-magnitude scaling avoids avoidable norm overflow/underflow
 * - rejection leaves vec unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_normalize_l2_inplace(top_vector* vec);

/*
 * Compute the squared Euclidean distance:
 *   sum_i (a[i] - b[i])^2
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either vector object or complete data range
 * - empty vectors produce 0.0
 * - accumulation avoids intermediate squaring overflow when distance is finite
 * - validation or overlap failure leaves both vectors and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_distance_squared(const top_vector* a, const top_vector* b, double* out_value);

/*
 * Compute the Euclidean distance:
 *   sqrt(sum_i (a[i] - b[i])^2)
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either vector object or complete data range
 * - empty vectors produce 0.0
 * - validation or overlap failure leaves both vectors and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_distance_l2(const top_vector* a, const top_vector* b, double* out_value);

/*
 * Add rhs into vec in place:
 *   vec[i] = vec[i] + rhs[i]
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_add_inplace(top_vector* vec, const top_vector* rhs);

/*
 * Subtract rhs from vec in place:
 *   vec[i] = vec[i] - rhs[i]
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_sub_inplace(top_vector* vec, const top_vector* rhs);

/*
 * Perform the AXPY operation:
 *   y = alpha * x + y
 *
 * Rules:
 * - x and y must be valid
 * - x and y must have the same shape
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_axpy(top_vector* y, double alpha, const top_vector* x);

/*
 * Elementwise multiplication in place:
 *   vec[i] = vec[i] * rhs[i]
 *
 * Rules:
 * - both vectors must be valid
 * - both vectors must have the same shape
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_hadamard_inplace(top_vector* vec, const top_vector* rhs);

/*
 * Negate every element in place:
 *   vec[i] = -vec[i]
 *
 * Rules:
 * - vec must be valid
 * - empty vector is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_negate_inplace(top_vector* vec);

/*
 * Release owned memory and restore the empty state.
 * Safe to call multiple times.
 */
void top_vector_destroy(top_vector* vec);

/*
 * Fill every element with the provided value.
 * Returns 1 on success, 0 on failure.
 */
int top_vector_fill(top_vector* vec, double value);

/*
 * Copy all elements from src into dst.
 * For this stage, both vectors must be valid and have equal length.
 * Returns 1 on success, 0 on failure.
 */
int top_vector_copy(top_vector* dst, const top_vector* src);

/*
 * Set one element if index is valid.
 * Returns 1 on success, 0 on failure.
 */
int top_vector_set(top_vector* vec, size_t index, double value);

/*
 * Read one element if index is valid.
 *
 * Rules:
 * - vec must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the vector object or its complete data range
 * - index must be in range
 * - validation, overlap, or index failure leaves vec and out_value unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_vector_get(const top_vector* vec, size_t index, double* out_value);

#endif
