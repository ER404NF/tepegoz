#ifndef TOP_MATRIX_H
#define TOP_MATRIX_H

#include <stddef.h>
#include <math.h>
#include "top_vector.h"
/*
 * TEPEGOZ 2D numeric container in row-major layout.
 *
 * Valid empty state:
 *   rows == 0
 *   cols == 0
 *   data == NULL
 *
 * Valid non-empty state:
 *   rows > 0
 *   cols > 0
 *   data != NULL
 *   data's complete owned byte range does not overlap this metadata object
 *
 * Any other combination is invalid.
 */
typedef struct top_matrix {
    size_t rows;
    size_t cols;
    double* data;
} top_matrix;

/* Optional count-domain validation: nonempty square, finite and nonnegative.
 * Existing confusion metric functions continue to support signed matrices. */
int top_matrix_confusion_counts_are_valid(const top_matrix* mat);

/* Binary-container policy: copy supports shifted data overlap (memmove).
 * Add/sub allow exact data aliasing but reject shifted overlap. Swapping
 * distinct owners requires disjoint data; metadata must not overlap the other
 * object or its data. Borrowed views must never be destroyed as owners. */

/*
 * Reset the matrix to the deterministic empty state.
 */
void top_matrix_set_empty(top_matrix* mat);

/*
 * Returns 1 if the matrix is valid according to the TEPEGOZ contract,
 * including representable allocation size and disjoint metadata/data ranges;
 * otherwise returns 0.
 */
int top_matrix_is_valid(const top_matrix* mat);

/*
 * Allocate storage for a matrix of shape rows x cols.
 *
 * Rules:
 * - mat must own no allocation on entry (fresh storage or exact empty state)
 * - rows == 0 and cols == 0 creates a valid empty matrix
 * - exactly one zero dimension is rejected
 * - every failure with non-NULL mat leaves the exact empty state
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_create(top_matrix* mat, size_t rows, size_t cols);

/*
 * Release owned memory and restore the empty state.
 * Safe to call multiple times.
 */
void top_matrix_destroy(top_matrix* mat);

/*
 * Fill every element with the provided value.
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_fill(top_matrix* mat, double value);

/*
 * Set one element if row and column are valid.
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_set(top_matrix* mat, size_t row, size_t col, double value);

/*
 * Read one element if row and column are valid.
 *
 * Rules:
 * - mat must be valid and row/col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or complete data range
 * - rejection leaves mat and out_value unchanged
 *
 * On success, writes the value to out_value and returns 1.
 * On failure, returns 0.
 */
int top_matrix_get(const top_matrix* mat, size_t row, size_t col, double* out_value);

/*
 * Returns 1 if both matrices are valid and have the same shape.
 *
 * For top_matrix, "same shape" means equal rows and equal cols.
 */
int top_matrix_same_shape(const top_matrix* a, const top_matrix* b);

/*
 * Returns 1 if both matrices are valid, have the same shape,
 * and all corresponding elements are equal. Otherwise returns 0.
 */
int top_matrix_equal(const top_matrix* a, const top_matrix* b);

/*
 * Copy all elements from src into dst.
 *
 * Rules:
 * - both matrices must be valid
 * - both matrices must have the same shape
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_copy(top_matrix* dst, const top_matrix* src);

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
int top_matrix_clone(top_matrix* dst, const top_matrix* src);

/*
 * Swap the full owned state of two matrices in O(1) time.
 *
 * Rules:
 * - both matrices must be valid
 * - after swap, both matrices remain valid
 * - data ownership is exchanged, not copied
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_swap(top_matrix* a, top_matrix* b);

/*
 * Set every element of the matrix to 0.0.
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_zero(top_matrix* mat);

/*
 * Scale every element of the matrix in place.
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_scale(top_matrix* mat, double factor);

/*
 * Add rhs into mat in place:
 *   mat[i,j] = mat[i,j] + rhs[i,j]
 *
 * Rules:
 * - both matrices must be valid
 * - both matrices must have the same shape
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_add_inplace(top_matrix* mat, const top_matrix* rhs);

/*
 * Subtract rhs from mat in place:
 *   mat[i,j] = mat[i,j] - rhs[i,j]
 *
 * Rules:
 * - both matrices must be valid
 * - both matrices must have the same shape
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_sub_inplace(top_matrix* mat, const top_matrix* rhs);

/*
 * Compute the transpose of src into dst.
 *
 * Rules:
 * - src must be valid
 * - dst must be valid and may be empty or already allocated
 * - dst and src must be distinct, with disjoint object and owned-data ranges
 * - on success, dst becomes a transposed owned copy of src
 * - validation or overlap failure leaves dst and src unchanged; allocation or
 *   computation failure after replacement begins leaves dst in valid empty state
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_transpose(top_matrix* dst, const top_matrix* src);

/*
 * Fill one entire row with the provided value.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_fill(top_matrix* mat, size_t row, double value);

/*
 * Fill one entire column with the provided value.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_fill(top_matrix* mat, size_t col, double value);

/*
 * Compute the sum of one row.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - finite elements use magnitude-scaled compensated summation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_sum(const top_matrix* mat, size_t row, double* out_value);

/*
 * Compute the sum of one column.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - finite elements use magnitude-scaled compensated summation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_sum(const top_matrix* mat, size_t col, double* out_value);

/*
 * Compute matrix-vector multiplication:
 *   dst = mat * vec
 *
 * Shapes:
 * - mat is (rows x cols)
 * - vec length must be cols
 * - dst length becomes rows
 *
 * Rules:
 * - mat must be valid
 * - vec must be valid
 * - vec length must match mat->cols
 * - dst must be valid and may be empty or already allocated
 * - dst's object and owned-data ranges must be disjoint from both input
 *   objects and their complete data ranges
 * - on success, dst becomes an owned result vector
 * - validation or overlap failure leaves all arguments unchanged; allocation
 *   or computation failure after replacement begins leaves dst valid and empty
 * - a finite row dot product that overflows direct accumulation is recomputed
 *   with magnitude scaling and compensated summation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_matvec_mul(top_vector* dst, const top_matrix* mat, const top_vector* vec);

/*
 * Compute the sum of all matrix elements.
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix sum is 0.0
 * - finite elements use magnitude-scaled compensated summation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_sum(const top_matrix* mat, double* out_value);

/*
 * Compute the maximum value in one row.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_max(const top_matrix* mat, size_t row, double* out_value);

/*
 * Compute the minimum value in one row.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_min(const top_matrix* mat, size_t row, double* out_value);

/*
 * Compute the maximum value in one column.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_max(const top_matrix* mat, size_t col, double* out_value);

/*
 * Compute the minimum value in one column.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_min(const top_matrix* mat, size_t col, double* out_value);

/*
 * Returns 1 if the matrix is square:
 *   rows == cols
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is considered square
 *
 * Returns 1 when square, otherwise 0.
 */
int top_matrix_is_square(const top_matrix* mat);

/*
 * Fill the diagonal of a square matrix with the provided value.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_fill_diagonal(top_matrix* mat, double value);

/*
 * Compute the trace of a square matrix:
 *   sum of diagonal elements
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix trace is 0.0
 * - finite diagonal elements use magnitude-scaled compensated summation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_trace(const top_matrix* mat, double* out_value);

/*
 * Convert a square matrix into the identity matrix in place.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_identity_inplace(top_matrix* mat);

/*
 * Compute matrix-matrix multiplication:
 *   dst = a * b
 *
 * Shapes:
 * - a is (m x n)
 * - b is (n x p)
 * - dst becomes (m x p)
 *
 * Rules:
 * - a and b must be valid
 * - a->cols must equal b->rows
 * - dst must be valid and may be empty or already allocated
 * - dst's object and owned-data ranges must be disjoint from both input
 *   objects and their complete data ranges
 * - on success, dst becomes an owned result matrix
 * - validation or overlap failure leaves all arguments unchanged; allocation
 *   or computation failure after replacement begins leaves dst valid and empty
 * - a finite output dot product that overflows direct accumulation is
 *   recomputed with magnitude scaling and compensated summation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_matmul(top_matrix* dst, const top_matrix* a, const top_matrix* b);

/*
 * Extract one row as an owned vector.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - dst must be valid and may be empty or already allocated
 * - dst's object and owned-data ranges must be disjoint from the matrix object
 *   and its complete data range
 * - on success, dst becomes an owned copy of the requested row
 * - validation or overlap failure leaves both arguments unchanged; allocation
 *   or extraction failure after replacement begins leaves dst valid and empty
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_get_row(top_vector* dst, const top_matrix* mat, size_t row);

/*
 * Extract one column as an owned vector.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - dst must be valid and may be empty or already allocated
 * - dst's object and owned-data ranges must be disjoint from the matrix object
 *   and its complete data range
 * - on success, dst becomes an owned copy of the requested column
 * - validation or overlap failure leaves both arguments unchanged; allocation
 *   or extraction failure after replacement begins leaves dst valid and empty
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_get_col(top_vector* dst, const top_matrix* mat, size_t col);

/*
 * Compute the arithmetic mean of all matrix elements.
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 * - finite elements are magnitude-scaled before compensated averaging
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean(const top_matrix* mat, double* out_value);

/*
 * Compute the arithmetic mean of one row.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 * - finite row elements are magnitude-scaled before compensated averaging
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_mean(const top_matrix* mat, size_t row, double* out_value);

/*
 * Compute the arithmetic mean of one column.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 * - finite column elements are magnitude-scaled before compensated averaging
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_mean(const top_matrix* mat, size_t col, double* out_value);

/*
 * Overwrite one row from a source vector.
 *
 * Rules:
 * - mat must be valid
 * - src must be valid
 * - row must be in range
 * - src length must equal mat->cols
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_set_row(top_matrix* mat, size_t row, const top_vector* src);

/*
 * Overwrite one column from a source vector.
 *
 * Rules:
 * - mat must be valid
 * - src must be valid
 * - col must be in range
 * - src length must equal mat->rows
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_set_col(top_matrix* mat, size_t col, const top_vector* src);

/*
 * Swap two rows in place.
 *
 * Rules:
 * - mat must be valid
 * - both row indices must be in range
 * - swapping the same row is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_swap_rows(top_matrix* mat, size_t row_a, size_t row_b);

/*
 * Swap two columns in place.
 *
 * Rules:
 * - mat must be valid
 * - both column indices must be in range
 * - swapping the same column is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_swap_cols(top_matrix* mat, size_t col_a, size_t col_b);

/*
 * Returns 1 if the matrix is symmetric:
 *   mat[i,j] == mat[j,i]
 *
 * Rules:
 * - mat must be valid
 * - matrix must be square
 * - empty matrix is considered symmetric
 *
 * Returns 1 when symmetric, otherwise 0.
 */
int top_matrix_is_symmetric(const top_matrix* mat);

/*
 * Returns 1 if the matrix is upper triangular:
 *   mat[row,col] == 0 for all row > col
 *
 * Rules:
 * - mat must be valid
 * - matrix must be square
 * - empty matrix is considered upper triangular
 *
 * Returns 1 when upper triangular, otherwise 0.
 */
int top_matrix_is_upper_triangular(const top_matrix* mat);

/*
 * Returns 1 if the matrix is lower triangular:
 *   mat[row,col] == 0 for all row < col
 *
 * Rules:
 * - mat must be valid
 * - matrix must be square
 * - empty matrix is considered lower triangular
 *
 * Returns 1 when lower triangular, otherwise 0.
 */
int top_matrix_is_lower_triangular(const top_matrix* mat);

/*
 * Zero all entries strictly above the diagonal:
 *   mat[row,col] = 0 when col > row
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_zero_upper_inplace(top_matrix* mat);

/*
 * Zero all entries strictly below the diagonal:
 *   mat[row,col] = 0 when row > col
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_zero_lower_inplace(top_matrix* mat);

/*
 * Extract the main diagonal as an owned vector.
 *
 * Diagonal length is:
 *   min(rows, cols)
 *
 * Rules:
 * - mat must be valid
 * - dst must be valid and may be empty or already allocated
 * - dst's object and owned-data ranges must be disjoint from the matrix object
 *   and its complete data range
 * - on success, dst becomes an owned copy of the diagonal
 * - validation or overlap failure leaves both arguments unchanged; allocation
 *   or extraction failure after replacement begins leaves dst valid and empty
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_get_diagonal(top_vector* dst, const top_matrix* mat);

/*
 * Returns 1 if all matrix elements are finite.
 *
 * Rules:
 * - mat must be valid
 * - empty matrix returns 1
 *
 * Returns 1 when all values are finite, otherwise 0.
 */
int top_matrix_all_finite(const top_matrix* mat);

/*
 * Compute the sum of squares of all matrix elements:
 *   sum(mat[i,j] * mat[i,j])
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix sum is 0.0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_sum_squares(const top_matrix* mat, double* out_value);

/*
 * Compute the Frobenius norm:
 *   sqrt(sum(mat[i,j]^2))
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or complete data range
 * - empty matrix norm is 0.0
 * - iterative hypot accumulation avoids avoidable square overflow
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_frobenius_norm(const top_matrix* mat, double* out_value);

/*
 * Compute the outer product of two vectors:
 *   dst[row,col] = a[row] * b[col]
 *
 * Shapes:
 * - a length = m
 * - b length = n
 * - dst becomes (m x n)
 *
 * Rules:
 * - a and b must be valid
 * - dst must be valid and may be empty or already allocated
 * - dst's object and owned-data ranges must be disjoint from both input
 *   objects and their complete data ranges
 * - on success, dst becomes an owned result matrix
 * - validation or overlap failure leaves all arguments unchanged; allocation
 *   or computation failure after replacement begins leaves dst valid and empty
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_outer_product(top_matrix* dst, const top_vector* a, const top_vector* b);

/*
 * Transpose a square matrix in place.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_transpose_inplace_square(top_matrix* mat);

/*
 * Add a scalar to every matrix element in place.
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_add_scalar_inplace(top_matrix* mat, double value);

/*
 * Subtract a scalar from every matrix element in place.
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_sub_scalar_inplace(top_matrix* mat, double value);

/*
 * Clamp every matrix element from below:
 *   mat[i,j] = max(mat[i,j], min_value)
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_clip_min_inplace(top_matrix* mat, double min_value);

/*
 * Clamp every matrix element from above:
 *   mat[i,j] = min(mat[i,j], max_value)
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_clip_max_inplace(top_matrix* mat, double max_value);

/*
 * Clamp every matrix element into the closed interval [min_value, max_value].
 *
 * Rules:
 * - mat must be valid
 * - min_value must be <= max_value
 * - NaN bounds are rejected
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_clip_inplace(top_matrix* mat, double min_value, double max_value);

/*
 * Compute the L2 norm of one row:
 *   sqrt(sum_j mat[row,j]^2)
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or complete data range
 * - empty matrix is rejected
 * - iterative hypot accumulation avoids avoidable square overflow
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_l2_norm(const top_matrix* mat, size_t row, double* out_value);

/*
 * Compute the L2 norm of one column:
 *   sqrt(sum_i mat[i,col]^2)
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or complete data range
 * - empty matrix is rejected
 * - iterative hypot accumulation avoids avoidable square overflow
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_l2_norm(const top_matrix* mat, size_t col, double* out_value);

/*
 * Normalize each row by its arithmetic sum:
 *   mat[row,col] = mat[row,col] / row_sum(row)
 *
 * Rules:
 * - mat must be valid
 * - all elements must be finite
 * - empty matrix is a valid no-op
 * - every row sum must be nonzero
 * - row sums use scaled compensated accumulation and scaled division
 * - every normalized output must be finite
 * - rejection leaves the complete matrix unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_normalize_rows_sum_inplace(top_matrix* mat);

/*
 * Normalize each column by its arithmetic sum:
 *   mat[row,col] = mat[row,col] / col_sum(col)
 *
 * Rules:
 * - mat must be valid
 * - all elements must be finite
 * - empty matrix is a valid no-op
 * - every column sum must be nonzero
 * - column sums use scaled compensated accumulation and scaled division
 * - every normalized output must be finite
 * - rejection leaves the complete matrix unchanged
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_normalize_cols_sum_inplace(top_matrix* mat);

/*
 * Normalize the whole matrix by its Frobenius norm:
 *   mat = mat / ||mat||_F
 *
 * Rules:
 * - mat must be valid
 * - all elements must be finite
 * - empty matrix is a valid no-op
 * - Frobenius norm must be nonzero
 * - maximum-magnitude scaling avoids unrepresentable norm intermediates
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_normalize_frobenius_inplace(top_matrix* mat);

/*
 * Compute the maximum absolute value in the whole matrix:
 *   max(|mat[i,j]|)
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_max_abs(const top_matrix* mat, double* out_value);

/*
 * Compute the maximum absolute value in one row:
 *   max_j |mat[row,j]|
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_max_abs(const top_matrix* mat, size_t row, double* out_value);

/*
 * Compute the maximum absolute value in one column:
 *   max_i |mat[i,col]|
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_max_abs(const top_matrix* mat, size_t col, double* out_value);

/*
 * Find the row-major first location of the maximum element.
 *
 * Rules:
 * - mat must be valid
 * - out_row must be non-NULL
 * - out_col must be non-NULL
 * - neither output may overlap the matrix object or its data
 * - the two output ranges must not overlap each other
 * - outputs are unchanged on failure
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_argmax(const top_matrix* mat, size_t* out_row, size_t* out_col);

/*
 * Find the row-major first location of the minimum element.
 *
 * Rules:
 * - mat must be valid
 * - out_row must be non-NULL
 * - out_col must be non-NULL
 * - neither output may overlap the matrix object or its data
 * - the two output ranges must not overlap each other
 * - outputs are unchanged on failure
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_argmin(const top_matrix* mat, size_t* out_row, size_t* out_col);

/*
 * Compute the sum of absolute values of all matrix elements:
 *   sum(|mat[i,j]|)
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - empty matrix sum is 0.0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_sum_abs(const top_matrix* mat, double* out_value);

/*
 * Compute the mean absolute value of all matrix elements:
 *   sum(|mat[i,j]|) / (rows * cols)
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 * - finite magnitudes are scaled before compensated averaging
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_abs(const top_matrix* mat, double* out_value);

/*
 * Compute the maximum absolute elementwise difference between two matrices:
 *   max(|a[i,j] - b[i,j]|)
 *
 * Rules:
 * - both matrices must be valid
 * - both matrices must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - all elements in both matrices must be finite
 * - empty matrices yield 0.0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_max_abs_diff(const top_matrix* a, const top_matrix* b, double* out_value);

/*
 * Returns 1 if two matrices are equal within absolute tolerance:
 *   |a[i,j] - b[i,j]| <= abs_tol for all elements
 *
 * Rules:
 * - both matrices must be valid
 * - both matrices must have the same shape
 * - abs_tol must be >= 0
 * - all elements in both matrices must be finite
 * - empty same-shaped matrices return 1
 *
 * Returns 1 when equal within tolerance, otherwise 0.
 */
int top_matrix_equal_tol(const top_matrix* a, const top_matrix* b, double abs_tol);

/*
 * Compute the root mean squared error between two matrices:
 *   sqrt(mean((a[i,j] - b[i,j])^2))
 *
 * Rules:
 * - both matrices must be valid
 * - both matrices must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - all elements in both matrices must be finite
 * - empty matrices yield 0.0
 * - squared errors are accumulated with dynamic scaling
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_rmse(const top_matrix* a, const top_matrix* b, double* out_value);

/*
 * Count the number of NaN elements.
 *
 * Rules:
 * - mat must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the matrix object or its data
 * - empty matrix count is 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_count_nan(const top_matrix* mat, size_t* out_count);

/*
 * Count the number of infinite elements (+Inf or -Inf).
 *
 * Rules:
 * - mat must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the matrix object or its data
 * - empty matrix count is 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_count_inf(const top_matrix* mat, size_t* out_count);

/*
 * Count the number of nonfinite elements (NaN or +/-Inf).
 *
 * Rules:
 * - mat must be valid
 * - out_count must be non-NULL
 * - out_count must not overlap the matrix object or its data
 * - empty matrix count is 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_count_nonfinite(const top_matrix* mat, size_t* out_count);

/*
 * Replace every NaN element with the provided replacement value.
 *
 * Rules:
 * - mat must be valid
 * - replacement must be finite
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_replace_nan_inplace(top_matrix* mat, double replacement);

/*
 * Replace every nonfinite element (NaN, +Inf, -Inf) with the provided
 * replacement value.
 *
 * Rules:
 * - mat must be valid
 * - replacement must be finite
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_replace_nonfinite_inplace(top_matrix* mat, double replacement);

/*
 * Negate every matrix element in place:
 *   mat[i,j] = -mat[i,j]
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_negate_inplace(top_matrix* mat);

/*
 * Replace every matrix element with its absolute value in place:
 *   mat[i,j] = |mat[i,j]|
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_abs_inplace(top_matrix* mat);

/*
 * Square every matrix element in place:
 *   mat[i,j] = mat[i,j] * mat[i,j]
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_square_inplace(top_matrix* mat);

/*
 * Take the square root of every matrix element in place:
 *   mat[i,j] = sqrt(mat[i,j])
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 * - all elements must be >= 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_sqrt_inplace(top_matrix* mat);

/*
 * Replace every matrix element with its reciprocal in place:
 *   mat[i,j] = 1.0 / mat[i,j]
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 * - no element may be 0.0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_reciprocal_inplace(top_matrix* mat);

/*
 * Apply exp to every matrix element in place:
 *   mat[i,j] = exp(mat[i,j])
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_exp_inplace(top_matrix* mat);

/*
 * Apply natural log to every matrix element in place:
 *   mat[i,j] = log(mat[i,j])
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 * - all elements must be > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_log_inplace(top_matrix* mat);

/*
 * Apply sigmoid to every matrix element in place:
 *   mat[i,j] = 1 / (1 + exp(-mat[i,j]))
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_sigmoid_inplace(top_matrix* mat);

/*
 * Apply tanh to every matrix element in place:
 *   mat[i,j] = tanh(mat[i,j])
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_tanh_inplace(top_matrix* mat);

/*
 * Apply ReLU to every matrix element in place:
 *   mat[i,j] = max(mat[i,j], 0.0)
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_relu_inplace(top_matrix* mat);

/*
 * Add a row vector to every row in place:
 *   mat[row,col] += row_vec[col]
 *
 * Rules:
 * - mat must be valid
 * - row_vec must be valid
 * - row_vec length must equal mat->cols
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_add_row_vector_inplace(top_matrix* mat, const top_vector* row_vec);

/*
 * Add a column vector to every column in place:
 *   mat[row,col] += col_vec[row]
 *
 * Rules:
 * - mat must be valid
 * - col_vec must be valid
 * - col_vec length must equal mat->rows
 * - empty matrix is a valid no-op
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_add_col_vector_inplace(top_matrix* mat, const top_vector* col_vec);

/*
 * Find the first maximum element in one row.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_col must be non-NULL
 * - out_col must not overlap the matrix object or its data
 * - out_col is unchanged on failure
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_argmax(const top_matrix* mat, size_t row, size_t* out_col);

/*
 * Find the first minimum element in one row.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_col must be non-NULL
 * - out_col must not overlap the matrix object or its data
 * - out_col is unchanged on failure
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_argmin(const top_matrix* mat, size_t row, size_t* out_col);

/*
 * Apply stable softmax to each row in place.
 *
 * For each row:
 *   y[col] = exp(x[col] - max_row) / sum_j exp(x[j] - max_row)
 *
 * Rules:
 * - mat must be valid
 * - all elements must be finite
 * - empty matrix is a valid no-op
 * - every row must have at least one column
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_softmax_inplace(top_matrix* mat);

/*
 * Find the first maximum element in one column.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_row must be non-NULL
 * - out_row must not overlap the matrix object or its data
 * - out_row is unchanged on failure
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_argmax(const top_matrix* mat, size_t col, size_t* out_row);

/*
 * Find the first minimum element in one column.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_row must be non-NULL
 * - out_row must not overlap the matrix object or its data
 * - out_row is unchanged on failure
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_argmin(const top_matrix* mat, size_t col, size_t* out_row);

/*
 * Apply stable softmax to each column in place.
 *
 * For each column:
 *   y[row] = exp(x[row] - max_col) / sum_i exp(x[i] - max_col)
 *
 * Rules:
 * - mat must be valid
 * - all elements must be finite
 * - empty matrix is a valid no-op
 * - every column must have at least one row
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_softmax_inplace(top_matrix* mat);

/*
 * Apply stable log-softmax to each row in place.
 *
 * For each row:
 *   y[col] = x[col] - log(sum_j exp(x[j]))
 *
 * Rules:
 * - mat must be valid
 * - all elements must be finite
 * - empty matrix is a valid no-op
 * - every row must have at least one column
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_log_softmax_inplace(top_matrix* mat);

/*
 * Apply stable log-softmax to each column in place.
 *
 * For each column:
 *   y[row] = x[row] - log(sum_i exp(x[i]))
 *
 * Rules:
 * - mat must be valid
 * - all elements must be finite
 * - empty matrix is a valid no-op
 * - every column must have at least one row
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_log_softmax_inplace(top_matrix* mat);

/*
 * Compute the sum of exponentials for one row:
 *   sum_j exp(mat[row,j])
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_sum_exp(const top_matrix* mat, size_t row, double* out_value);

/*
 * Compute the sum of exponentials for one column:
 *   sum_i exp(mat[i,col])
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_sum_exp(const top_matrix* mat, size_t col, double* out_value);

/*
 * Compute mean cross-entropy loss for one-hot targets:
 *   mean_r -sum_c targets[r,c] * log(probs[r,c])
 *
 * Rules:
 * - probs and targets must be valid
 * - probs and targets must have same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - matrix must be non-empty
 * - probs must be finite and > 0
 * - targets must be row-wise one-hot with exact 0/1 values
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_cross_entropy_mean_one_hot(const top_matrix* probs,
                                          const top_matrix* targets,
                                          double* out_value);

/*
 * Compute mean negative log-likelihood loss for one-hot targets using log-probs:
 *   mean_r -sum_c targets[r,c] * log_probs[r,c]
 *
 * Rules:
 * - log_probs and targets must be valid
 * - log_probs and targets must have same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - matrix must be non-empty
 * - log_probs must be finite
 * - targets must be row-wise one-hot with exact 0/1 values
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_nll_mean_one_hot(const top_matrix* log_probs,
                                const top_matrix* targets,
                                double* out_value);

/*
 * Compute row-wise argmax classification accuracy against one-hot targets:
 *   correct_rows / total_rows
 *
 * Rules:
 * - scores and targets must be valid
 * - scores and targets must have same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - matrix must be non-empty
 * - scores must be finite
 * - targets must be row-wise one-hot with exact 0/1 values
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_accuracy_one_hot_argmax(const top_matrix* scores,
                                       const top_matrix* targets,
                                       double* out_value);

/*
 * Returns 1 if every row sum is within absolute tolerance of target_value:
 *   |row_sum - target_value| <= abs_tol
 *
 * Rules:
 * - mat must be valid
 * - target_value must be finite
 * - abs_tol must be finite and >= 0
 * - all matrix elements must be finite
 * - empty matrix is considered valid
 *
 * Returns 1 when the property holds, otherwise 0.
 */
int top_matrix_rows_sum_to_value_tol(const top_matrix* mat, double target_value, double abs_tol);

/*
 * Returns 1 if every column sum is within absolute tolerance of target_value:
 *   |col_sum - target_value| <= abs_tol
 *
 * Rules:
 * - mat must be valid
 * - target_value must be finite
 * - abs_tol must be finite and >= 0
 * - all matrix elements must be finite
 * - empty matrix is considered valid
 *
 * Returns 1 when the property holds, otherwise 0.
 */
int top_matrix_cols_sum_to_value_tol(const top_matrix* mat, double target_value, double abs_tol);

/*
 * Returns 1 if every row is a probability distribution:
 * - all entries are finite
 * - all entries are >= 0
 * - every row sums to 1 within abs_tol
 *
 * Rules:
 * - mat must be valid
 * - abs_tol must be finite and >= 0
 * - empty matrix is considered valid
 *
 * Returns 1 when the property holds, otherwise 0.
 */
int top_matrix_rows_are_probability_distributions(const top_matrix* mat, double abs_tol);

/*
 * Returns 1 if every column is a probability distribution:
 * - all entries are finite
 * - all entries are >= 0
 * - every column sums to 1 within abs_tol
 *
 * Rules:
 * - mat must be valid
 * - abs_tol must be finite and >= 0
 * - empty matrix is considered valid
 *
 * Returns 1 when the property holds, otherwise 0.
 */
int top_matrix_cols_are_probability_distributions(const top_matrix* mat, double abs_tol);

/*
 * Returns 1 if every row is exactly one-hot:
 * - entries are exact 0 or 1
 * - each row contains exactly one 1
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is considered valid
 *
 * Returns 1 when the property holds, otherwise 0.
 */
int top_matrix_rows_are_one_hot(const top_matrix* mat);

/*
 * Returns 1 if every column is exactly one-hot:
 * - entries are exact 0 or 1
 * - each column contains exactly one 1
 *
 * Rules:
 * - mat must be valid
 * - empty matrix is considered valid
 *
 * Returns 1 when the property holds, otherwise 0.
 */
int top_matrix_cols_are_one_hot(const top_matrix* mat);

/*
 * Compute Shannon entropy of one row:
 *   H(row) = -sum_c p[c] * log(p[c])
 *
 * Convention:
 * - 0 * log(0) is treated as 0
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - the row must be a probability distribution within abs_tol
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_entropy(const top_matrix* mat, size_t row, double abs_tol, double* out_value);

/*
 * Compute Shannon entropy of one column:
 *   H(col) = -sum_r p[r] * log(p[r])
 *
 * Convention:
 * - 0 * log(0) is treated as 0
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - the column must be a probability distribution within abs_tol
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_entropy(const top_matrix* mat, size_t col, double abs_tol, double* out_value);

/*
 * Compute the mean entropy across all rows.
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - every row must be a probability distribution within abs_tol
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_row_entropy(const top_matrix* mat, double abs_tol, double* out_value);

/*
 * Compute the mean entropy across all columns.
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - every column must be a probability distribution within abs_tol
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_col_entropy(const top_matrix* mat, double abs_tol, double* out_value);

/*
 * Compute cross-entropy between one row of target probabilities p and one row
 * of predicted probabilities q:
 *   H(p, q) = -sum_c p[c] * log(q[c])
 *
 * Convention:
 * - 0 * log(0) is treated as 0
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - row must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - the selected rows in p and q must each be probability distributions
 * - q[c] must be > 0 whenever p[c] > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_cross_entropy(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t row,
                                 double abs_tol,
                                 double* out_value);

/*
 * Compute cross-entropy between one column of target probabilities p and one
 * column of predicted probabilities q:
 *   H(p, q) = -sum_r p[r] * log(q[r])
 *
 * Convention:
 * - 0 * log(0) is treated as 0
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - col must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - the selected columns in p and q must each be probability distributions
 * - q[r] must be > 0 whenever p[r] > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_cross_entropy(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t col,
                                 double abs_tol,
                                 double* out_value);

/*
 * Compute KL divergence between one row of target probabilities p and one row
 * of predicted probabilities q:
 *   KL(p || q) = sum_c p[c] * log(p[c] / q[c])
 *
 * Convention:
 * - 0 * log(0 / q) is treated as 0
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - row must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - the selected rows in p and q must each be probability distributions
 * - q[c] must be > 0 whenever p[c] > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_kl_divergence(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t row,
                                 double abs_tol,
                                 double* out_value);

/*
 * Compute KL divergence between one column of target probabilities p and one
 * column of predicted probabilities q:
 *   KL(p || q) = sum_r p[r] * log(p[r] / q[r])
 *
 * Convention:
 * - 0 * log(0 / q) is treated as 0
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - col must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - the selected columns in p and q must each be probability distributions
 * - q[r] must be > 0 whenever p[r] > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_kl_divergence(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t col,
                                 double abs_tol,
                                 double* out_value);

/*
 * Compute the mean KL divergence across all rows:
 *   mean_r KL(p_row_r || q_row_r)
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - matrices must be non-empty
 * - every row in p and q must be a probability distribution
 * - q[c] must be > 0 whenever p[c] > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_row_kl_divergence(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value);

/*
 * Compute the mean KL divergence across all columns:
 *   mean_c KL(p_col_c || q_col_c)
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - matrices must be non-empty
 * - every column in p and q must be a probability distribution
 * - q[r] must be > 0 whenever p[r] > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_col_kl_divergence(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value);

/*
 * Compute Jensen-Shannon divergence between one row of p and one row of q:
 *   JS(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)
 *   where m = 0.5 * (p + q)
 *
 * Convention:
 * - 0 * log(0 / m) is treated as 0
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - row must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - the selected rows in p and q must each be probability distributions
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_js_divergence(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t row,
                                 double abs_tol,
                                 double* out_value);

/*
 * Compute Jensen-Shannon divergence between one column of p and one column of q:
 *   JS(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)
 *   where m = 0.5 * (p + q)
 *
 * Convention:
 * - 0 * log(0 / m) is treated as 0
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - col must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - the selected columns in p and q must each be probability distributions
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_js_divergence(const top_matrix* p,
                                 const top_matrix* q,
                                 size_t col,
                                 double abs_tol,
                                 double* out_value);

/*
 * Compute the mean Jensen-Shannon divergence across all rows:
 *   mean_r JS(p_row_r, q_row_r)
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - matrices must be non-empty
 * - every row in p and q must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_row_js_divergence(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value);

/*
 * Compute the mean Jensen-Shannon divergence across all columns:
 *   mean_c JS(p_col_c, q_col_c)
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - matrices must be non-empty
 * - every column in p and q must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_col_js_divergence(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value);

/*
 * Compute the mean cross-entropy across all rows:
 *   mean_r H(p_row_r, q_row_r)
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - matrices must be non-empty
 * - every row in p and q must be a probability distribution
 * - q[c] must be > 0 whenever p[c] > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_row_cross_entropy(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value);

/*
 * Compute the mean cross-entropy across all columns:
 *   mean_c H(p_col_c, q_col_c)
 *
 * Rules:
 * - p and q must be valid
 * - p and q must have the same shape
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - matrices must be non-empty
 * - every column in p and q must be a probability distribution
 * - q[r] must be > 0 whenever p[r] > 0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_col_cross_entropy(const top_matrix* p,
                                      const top_matrix* q,
                                      double abs_tol,
                                      double* out_value);

/*
 * Compute perplexity of one row:
 *   exp(H(row))
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - the selected row must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_perplexity(const top_matrix* mat,
                              size_t row,
                              double abs_tol,
                              double* out_value);

/*
 * Compute perplexity of one column:
 *   exp(H(col))
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - the selected column must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_perplexity(const top_matrix* mat,
                              size_t col,
                              double abs_tol,
                              double* out_value);

/*
 * Compute mean perplexity across all rows:
 *   mean_r exp(H(row_r))
 *
 * Rules:
 * - mat must be valid
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - matrix must be non-empty
 * - every row must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_row_perplexity(const top_matrix* mat,
                                   double abs_tol,
                                   double* out_value);

/*
 * Compute mean perplexity across all columns:
 *   mean_c exp(H(col_c))
 *
 * Rules:
 * - mat must be valid
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - matrix must be non-empty
 * - every column must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_col_perplexity(const top_matrix* mat,
                                   double abs_tol,
                                   double* out_value);

/*
 * Compute Gini impurity of one row:
 *   G(row) = 1 - sum_c p[c]^2
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - the selected row must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_gini_impurity(const top_matrix* mat,
                                 size_t row,
                                 double abs_tol,
                                 double* out_value);

/*
 * Compute Gini impurity of one column:
 *   G(col) = 1 - sum_r p[r]^2
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - the selected column must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_gini_impurity(const top_matrix* mat,
                                 size_t col,
                                 double abs_tol,
                                 double* out_value);

/*
 * Compute mean Gini impurity across all rows.
 *
 * Rules:
 * - mat must be valid
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - matrix must be non-empty
 * - every row must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_row_gini_impurity(const top_matrix* mat,
                                      double abs_tol,
                                      double* out_value);

/*
 * Compute mean Gini impurity across all columns.
 *
 * Rules:
 * - mat must be valid
 * - abs_tol must be finite and >= 0
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - matrix must be non-empty
 * - every column must be a probability distribution
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_mean_col_gini_impurity(const top_matrix* mat,
                                      double abs_tol,
                                      double* out_value);

/*
 * Return the active class index for one exact one-hot row.
 *
 * Rules:
 * - mat must be valid
 * - row must be in range
 * - out_col must be non-NULL
 * - out_col must not overlap the matrix object or its data
 * - the selected row must be exactly one-hot
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_row_one_hot_index(const top_matrix* mat,
                                 size_t row,
                                 size_t* out_col);

/*
 * Return the active class index for one exact one-hot column.
 *
 * Rules:
 * - mat must be valid
 * - col must be in range
 * - out_row must be non-NULL
 * - out_row must not overlap the matrix object or its data
 * - the selected column must be exactly one-hot
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_col_one_hot_index(const top_matrix* mat,
                                 size_t col,
                                 size_t* out_row);

/*
 * Count how many rows are classified correctly by row-wise argmax against
 * row-wise one-hot targets.
 *
 * Rules:
 * - scores and targets must be valid
 * - scores and targets must have the same shape
 * - out_count must be non-NULL
 * - out_count must not overlap either matrix object or its data
 * - matrices must be non-empty
 * - scores must be finite
 * - targets must be row-wise exact one-hot
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_count_correct_one_hot_argmax(const top_matrix* scores,
                                            const top_matrix* targets,
                                            size_t* out_count);

/*
 * Count how many rows are classified incorrectly by row-wise argmax against
 * row-wise one-hot targets.
 *
 * Rules:
 * - scores and targets must be valid
 * - scores and targets must have the same shape
 * - out_count must be non-NULL
 * - out_count must not overlap either matrix object or its data
 * - matrices must be non-empty
 * - scores must be finite
 * - targets must be row-wise exact one-hot
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_count_incorrect_one_hot_argmax(const top_matrix* scores,
                                              const top_matrix* targets,
                                              size_t* out_count);

/*
 * Compute classification error rate against row-wise one-hot targets:
 *   incorrect_rows / total_rows
 *
 * Rules:
 * - scores and targets must be valid
 * - scores and targets must have the same shape
 * - out_value must be non-NULL
 * - out_value must not overlap either matrix object or its data
 * - matrices must be non-empty
 * - scores must be finite
 * - targets must be row-wise exact one-hot
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_error_rate_one_hot_argmax(const top_matrix* scores,
                                         const top_matrix* targets,
                                         double* out_value);

/*
 * Build a confusion matrix from row-wise argmax predictions and row-wise
 * one-hot targets.
 *
 * Convention:
 * - rows = true classes
 * - cols = predicted classes
 *
 * Shape:
 * - if scores has shape (n_rows x n_classes),
 *   dst becomes (n_classes x n_classes)
 *
 * Rules:
 * - scores and targets must be valid
 * - scores and targets must have the same shape
 * - matrices must be non-empty
 * - scores must be finite
 * - targets must be row-wise exact one-hot
 * - dst must be valid and may be empty or already allocated
 * - dst's object and owned-data ranges must be disjoint from both input
 *   objects and their complete data ranges
 * - validation or overlap failure leaves all arguments unchanged; allocation
 *   or construction failure after replacement begins leaves dst valid and empty
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_matrix_one_hot_argmax(top_matrix* dst,
                                               const top_matrix* scores,
                                               const top_matrix* targets);

/*
 * Compute the trace of a confusion matrix:
 *   sum_i mat[i,i]
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix trace is 0.0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_trace(const top_matrix* mat, double* out_value);

/*
 * Compute the total count stored in a confusion matrix:
 *   sum_{i,j} mat[i,j]
 *
 * Rules:
 * - mat must be valid
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix total is 0.0
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_total(const top_matrix* mat, double* out_value);

/*
 * Compute accuracy from a confusion matrix:
 *   trace / total
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - total must be > 0
 * - trace and total are accumulated in one magnitude-scaled domain
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_accuracy(const top_matrix* mat, double* out_value);

/*
 * Compute error rate from a confusion matrix:
 *   1.0 - accuracy
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - total must be > 0
 * - inherits accuracy's magnitude-scaled trace/total reduction
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_error_rate(const top_matrix* mat, double* out_value);

/*
 * Compute the sum of one row in a confusion matrix.
 *
 * Convention:
 * - rows = true classes
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - row must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_row_sum(const top_matrix* mat,
                                 size_t row,
                                 double* out_value);

/*
 * Compute the sum of one column in a confusion matrix.
 *
 * Convention:
 * - cols = predicted classes
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - col must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_col_sum(const top_matrix* mat,
                                 size_t col,
                                 double* out_value);

/*
 * Compute precision for one class from a confusion matrix:
 *   TP / predicted_count
 *
 * Convention:
 * - rows = true classes
 * - cols = predicted classes
 * - TP is mat[class_index, class_index]
 *
 * Convention for zero denominator:
 * - if predicted_count == 0, precision is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - TP and predicted_count are evaluated in a shared magnitude-scaled domain
 * - predicted_count uses compensated summation to retain cancellation residuals
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_precision_for_class(const top_matrix* mat,
                                             size_t class_index,
                                             double* out_value);

/*
 * Compute recall for one class from a confusion matrix:
 *   TP / actual_count
 *
 * Convention:
 * - rows = true classes
 * - cols = predicted classes
 * - TP is mat[class_index, class_index]
 *
 * Convention for zero denominator:
 * - if actual_count == 0, recall is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - TP and actual_count are evaluated in a shared magnitude-scaled domain
 * - actual_count uses compensated summation to retain cancellation residuals
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_recall_for_class(const top_matrix* mat,
                                          size_t class_index,
                                          double* out_value);

/*
 * Compute F1 score for one class from a confusion matrix:
 *   2 * precision * recall / (precision + recall)
 *
 * Convention for zero denominator:
 * - if precision + recall == 0, F1 is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - harmonic mean keeps the smaller-magnitude metric unscaled and divides by
 *   half of (1 + smaller/larger), retaining tiny results across wide metric ranges
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_f1_for_class(const top_matrix* mat,
                                      size_t class_index,
                                      double* out_value);

/*
 * Return true positives for one class from a confusion matrix:
 *   TP = mat[class_index, class_index]
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_true_positive_for_class(const top_matrix* mat,
                                                 size_t class_index,
                                                 double* out_value);

/*
 * Return false positives for one class from a confusion matrix:
 *   FP = sum of the selected predicted-class column excluding its diagonal TP
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - off-diagonal counts use magnitude-scaled compensated accumulation
 * - a non-finite final FP is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_false_positive_for_class(const top_matrix* mat,
                                                  size_t class_index,
                                                  double* out_value);

/*
 * Return false negatives for one class from a confusion matrix:
 *   FN = sum of the selected true-class row excluding its diagonal TP
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - off-diagonal counts use magnitude-scaled compensated accumulation
 * - a non-finite final FN is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_false_negative_for_class(const top_matrix* mat,
                                                  size_t class_index,
                                                  double* out_value);

/*
 * Return true negatives for one class from a confusion matrix:
 *   TN = sum of entries outside the selected class row and column
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - retained-submatrix counts use magnitude-scaled compensated accumulation
 * - a non-finite final TN is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_true_negative_for_class(const top_matrix* mat,
                                                 size_t class_index,
                                                 double* out_value);

/*
 * Compute specificity for one class from a confusion matrix:
 *   TN / (TN + FP)
 *
 * Convention for zero denominator:
 * - if (TN + FP) == 0, specificity is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - TN and FP are reduced from entries in a shared magnitude-scaled domain;
 *   raw counts need not be representable (the unused class row is excluded)
 * - TN + FP is independently compensated from entries, not from rounded counts
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_specificity_for_class(const top_matrix* mat,
                                               size_t class_index,
                                               double* out_value);

/*
 * Compute negative predictive value for one class from a confusion matrix:
 *   TN / (TN + FN)
 *
 * Convention for zero denominator:
 * - if (TN + FN) == 0, NPV is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - TN and FN are reduced from entries in a shared magnitude-scaled domain;
 *   raw counts need not be representable (the unused class column is excluded)
 * - TN + FN is independently compensated from entries, not from rounded counts
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_negative_predictive_value_for_class(const top_matrix* mat,
                                                             size_t class_index,
                                                             double* out_value);

/*
 * Compute false discovery rate for one class from a confusion matrix:
 *   FP / (TP + FP)
 *
 * Convention for zero denominator:
 * - if (TP + FP) == 0, FDR is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - TP and FP are formed from the selected column in a shared entry-scaled
 *   domain, without materializing an overflowing raw FP count
 * - TP + FP is independently compensated from the column, not rounded counts
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_false_discovery_rate_for_class(const top_matrix* mat,
                                                        size_t class_index,
                                                        double* out_value);

/*
 * Compute false negative rate for one class from a confusion matrix:
 *   FN / (TP + FN)
 *
 * Convention for zero denominator:
 * - if (TP + FN) == 0, FNR is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - TP and FN are formed from the selected row in a shared entry-scaled
 *   domain, without materializing an overflowing raw FN count
 * - TP + FN is independently compensated from the full row, not rounded counts
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_false_negative_rate_for_class(const top_matrix* mat,
                                                       size_t class_index,
                                                       double* out_value);

/*
 * Compute false positive rate for one class from a confusion matrix:
 *   FP / (FP + TN)
 *
 * Convention for zero denominator:
 * - if (FP + TN) == 0, FPR is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - FP and TN are reduced from entries in a shared magnitude-scaled domain;
 *   raw counts need not be representable (the unused class row is excluded)
 * - FP + TN is independently compensated from entries, not from rounded counts
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_false_positive_rate_for_class(const top_matrix* mat,
                                                       size_t class_index,
                                                       double* out_value);

/*
 * Compute balanced accuracy for one class from a confusion matrix:
 *   (recall + specificity) / 2
 * Finite-rate sum overflow uses half-rate addition; otherwise sum first
 * to preserve equal subnormal rates and ordinary nonfinite propagation.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_balanced_accuracy_for_class(const top_matrix* mat,
                                                     size_t class_index,
                                                     double* out_value);


/*
 * Compute macro-averaged precision across all classes:
 *   mean_c precision(c)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - finite per-class metrics use scaled, compensated averaging;
 *   nonfinite derived metrics retain ordinary arithmetic propagation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_precision(const top_matrix* mat,
                                         double* out_value);

/*
 * Compute macro-averaged recall across all classes:
 *   mean_c recall(c)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - finite per-class metrics use scaled, compensated averaging;
 *   nonfinite derived metrics retain ordinary arithmetic propagation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_recall(const top_matrix* mat,
                                      double* out_value);

/*
 * Compute macro-averaged F1 across all classes:
 *   mean_c F1(c)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - finite per-class scores use scaled, compensated averaging;
 *   nonfinite derived scores retain ordinary arithmetic propagation
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_f1(const top_matrix* mat,
                                  double* out_value);

/*
 * Compute micro-averaged precision across all classes:
 *   sum_c TP(c) / (sum_c TP(c) + sum_c FP(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro precision is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - diagonal and total entries use shared scaling and compensated sums,
 *   without materializing per-class raw counts
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_precision(const top_matrix* mat,
                                         double* out_value);

/*
 * Compute micro-averaged recall across all classes:
 *   sum_c TP(c) / (sum_c TP(c) + sum_c FN(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro recall is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - uses micro precision's scaled, compensated diagonal/total reduction:
 *   summed FN and summed FP both count each off-diagonal entry once
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_recall(const top_matrix* mat,
                                      double* out_value);

/*
 * Compute micro-averaged F1 across all classes.
 *
 * Since micro precision and micro recall are aggregated first:
 *   micro_f1 = 2 * micro_precision * micro_recall
 *              / (micro_precision + micro_recall)
 *
 * Convention for zero denominator:
 * - if (micro_precision + micro_recall) == 0, micro F1 is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - micro precision equals micro recall for this full matrix; F1 reuses the
 *   same scaled, compensated diagonal/total reduction without product arithmetic
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_f1(const top_matrix* mat,
                                  double* out_value);

/*
 * Compute macro-averaged specificity across all classes:
 *   mean_c specificity(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_specificity(const top_matrix* mat,
                                           double* out_value);

/*
 * Compute macro-averaged balanced accuracy across all classes:
 *   mean_c balanced_accuracy(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_balanced_accuracy(const top_matrix* mat,
                                                 double* out_value);

/*
 * Compute weighted precision across all classes:
 *   sum_c support(c) * precision(c) / total_support
 * Support and finite weighted-term sums use independent compensation.
 * Nonfinite sums or subnormal/zero-rounded products use exponent-scaled recomputation
 * when class metrics are finite.
 * Nonfinite class metrics retain ordinary propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_precision(const top_matrix* mat,
                                            double* out_value);

/*
 * Compute weighted F1 across all classes:
 * Support and finite weighted-term sums use independent compensation.
 * Nonfinite sums or subnormal/zero-rounded products use exponent-scaled recomputation
 * when class metrics are finite; nonfinite class metrics retain propagation.
 *   sum_c support(c) * F1(c) / total_support
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_f1(const top_matrix* mat,
                                     double* out_value);

/*
 * Compute weighted recall across all classes:
 * For nonzero-support rows, cancel support against recall's denominator;
 * zero-support rows contribute zero. Numerator and support sums are compensated.
 *   sum_c support(c) * recall(c) / total_support
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_recall(const top_matrix* mat,
                                         double* out_value);

/*
 * Compute weighted specificity across all classes:
 * Support and finite weighted-term sums use independent compensation.
 * Nonfinite sums or subnormal/zero-rounded products use exponent-scaled
 * recomputation when class metrics are finite; nonfinite class metrics propagate.
 *   sum_c support(c) * specificity(c) / total_support
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_specificity(const top_matrix* mat,
                                              double* out_value);

/*
 * Compute weighted balanced accuracy across all classes:
 * Support and finite weighted-term sums use independent compensation.
 * Nonfinite sums or subnormal/zero-rounded products use exponent-scaled
 * recomputation when class metrics are finite; nonfinite class metrics propagate.
 *   sum_c support(c) * balanced_accuracy(c) / total_support
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_balanced_accuracy(const top_matrix* mat,
                                                    double* out_value);

/*
 * Compute macro-averaged negative predictive value across all classes:
 *   mean_c NPV(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_negative_predictive_value(const top_matrix* mat,
                                                         double* out_value);

/*
 * Compute macro-averaged false positive rate across all classes:
 *   mean_c FPR(c)
 * Finite class rates use scaled, compensated averaging; nonfinite derived
 * rates retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_false_positive_rate(const top_matrix* mat,
                                                   double* out_value);

/*
 * Compute weighted negative predictive value across all classes:
 * Support and finite weighted-term sums use independent compensation.
 * Nonfinite sums or subnormal/zero-rounded products use exponent-scaled
 * recomputation when class metrics are finite; nonfinite class metrics propagate.
 *   sum_c support(c) * NPV(c) / total_support
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_negative_predictive_value(const top_matrix* mat,
                                                            double* out_value);

/*
 * Compute weighted false positive rate across all classes:
 *   sum_c support(c) * FPR(c) / total_support
 *
 * Support and finite weighted-term reductions use independent compensation;
 * finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation. Nonfinite class metrics retain propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_false_positive_rate(const top_matrix* mat,
                                                      double* out_value);

/*
 * Compute weighted false negative rate across all classes:
 *   sum_c support(c) * FNR(c) / total_support
 * Nonzero row supports cancel the class denominator: directly accumulate
 * off-diagonal entries from those rows in a shared scaled domain. Rows with
 * zero support contribute zero. Numerator and support sums are compensated;
 * no intermediate class FNR or raw row sum must be representable.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_false_negative_rate(const top_matrix* mat,
                                                      double* out_value);

/*
 * Compute macro-averaged false negative rate across all classes:
 *   mean_c FNR(c)
 * Finite class rates use scaled, compensated averaging; nonfinite derived
 * rates retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_false_negative_rate(const top_matrix* mat,
                                                   double* out_value);

/*
 * Compute macro-averaged false discovery rate across all classes:
 *   mean_c FDR(c)
 * Finite class rates use scaled, compensated averaging; nonfinite derived
 * rates retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_false_discovery_rate(const top_matrix* mat,
                                                    double* out_value);

/*
 * Compute weighted false discovery rate across all classes:
 * Support and finite weighted-term sums use independent compensation.
 * Finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation; nonfinite class metrics retain propagation.
 *   sum_c support(c) * FDR(c) / total_support
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_false_discovery_rate(const top_matrix* mat,
                                                       double* out_value);

/*
 * Compute micro-averaged negative predictive value across all classes:
 *   sum_c TN(c) / (sum_c TN(c) + sum_c FN(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro NPV is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - scaled entries are reduced with compensation using TN multiplicities
 *   (n-1 for diagonal, n-2 otherwise); raw per-class counts are not formed
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_negative_predictive_value(const top_matrix* mat,
                                                         double* out_value);

/*
 * Compute micro-averaged specificity across all classes:
 *   sum_c TN(c) / (sum_c TN(c) + sum_c FP(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro specificity is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - uses micro NPV's entry-scaled, compensated TN reduction, since summed
 *   FP and summed FN each count every off-diagonal entry once
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_specificity(const top_matrix* mat,
                                           double* out_value);

/*
 * Compute micro-averaged false positive rate across all classes:
 *   sum_c FP(c) / (sum_c FP(c) + sum_c TN(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro FPR is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - off-diagonal and total entries use shared scaling and compensated sums;
 *   denominator is (n-1) times total, with no per-class raw counts
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_false_positive_rate(const top_matrix* mat,
                                                   double* out_value);

/*
 * Compute micro-averaged balanced accuracy across all classes:
 *   (micro_recall + micro_specificity) / 2
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - averaging avoids overflow of finite operands while preserving equal subnormals
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_balanced_accuracy(const top_matrix* mat,
                                                 double* out_value);

/*
 * Compute micro-averaged false negative rate across all classes:
 *   sum_c FN(c) / (sum_c TP(c) + sum_c FN(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro FNR is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - off-diagonal and total entries use shared scaling and compensated sums,
 *   avoiding per-class raw counts and subtraction from recall
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_false_negative_rate(const top_matrix* mat,
                                                   double* out_value);

/*
 * Compute micro-averaged false discovery rate across all classes:
 *   sum_c FP(c) / (sum_c TP(c) + sum_c FP(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro FDR is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - uses micro FNR's scaled, compensated off-diagonal/total reduction;
 *   summed FP and summed FN include the same entries
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_false_discovery_rate(const top_matrix* mat,
                                                    double* out_value);

/*
 * Compute one-vs-rest Matthews correlation coefficient for one class:
 *   (TP * TN - FP * FN) /
 *   sqrt((TP + FP)(TP + FN)(TN + FP)(TN + FN))
 *
 * Convention for zero denominator:
 * - if denominator == 0, MCC is defined as 0.0
 * - each count uses its own entry scale and compensated reduction; raw counts
 *   need not be representable and unrelated counts do not erase tiny counts
 * - count and marginal exponents are retained through the product calculation
 * - product exponents are tracked separately to avoid intermediate underflow
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_matthews_corrcoef_for_class(const top_matrix* mat,
                                                     size_t class_index,
                                                     double* out_value);

/*
 * Compute Youden's informedness for one class:
 *   recall + specificity - 1
 * Compensated three-term evaluation retains tiny rates next to one.
 * Nonfinite rates or overflowing rate sums keep ordinary propagation.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_informedness_for_class(const top_matrix* mat,
                                                size_t class_index,
                                                double* out_value);

/*
 * Compute markedness for one class:
 * Compensated three-term evaluation retains tiny precision or NPV next to
 * one. Nonfinite rates or overflowing rate sums keep ordinary propagation.
 *   precision + negative_predictive_value - 1
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_markedness_for_class(const top_matrix* mat,
                                              size_t class_index,
                                              double* out_value);

/*
 * Compute macro-averaged Matthews correlation coefficient across all classes:
 *   mean_c MCC(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_matthews_corrcoef(const top_matrix* mat,
                                                 double* out_value);

/*
 * Compute weighted Matthews correlation coefficient across all classes:
 *   sum_c support(c) * MCC(c) / total_support
 * Support and finite weighted-term sums use independent compensation.
 * Finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation; nonfinite class metrics retain propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_matthews_corrcoef(const top_matrix* mat,
                                                    double* out_value);

/*
 * Compute macro-averaged informedness across all classes:
 *   mean_c informedness(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_informedness(const top_matrix* mat,
                                            double* out_value);

/*
 * Compute weighted informedness across all classes:
 *   sum_c support(c) * informedness(c) / total_support
 *
 * Support and finite weighted-term sums use independent compensation;
 * finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation. Nonfinite class metrics retain propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_informedness(const top_matrix* mat,
                                               double* out_value);

/*
 * Compute macro-averaged markedness across all classes:
 *   mean_c markedness(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_markedness(const top_matrix* mat,
                                          double* out_value);

/*
 * Compute weighted markedness across all classes:
 *   sum_c support(c) * markedness(c) / total_support
 *
 * Support and finite weighted-term sums use independent compensation;
 * finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation. Nonfinite class metrics retain propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_markedness(const top_matrix* mat,
                                             double* out_value);

/*
 * Compute micro-averaged informedness across all classes:
 *   micro_recall + micro_specificity - 1
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_informedness(const top_matrix* mat,
                                            double* out_value);

/*
 * Compute micro-averaged markedness across all classes:
 *   micro_precision + micro_negative_predictive_value - 1
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_markedness(const top_matrix* mat,
                                          double* out_value);

/*
 * Compute expected accuracy for Cohen's kappa from a confusion matrix:
 *   sum_c row_sum(c) * col_sum(c) / total^2
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total must be > 0
 * - the total and marginals share a magnitude-scaled domain before products
 *   to avoid avoidable overflow
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_expected_accuracy(const top_matrix* mat,
                                           double* out_value);

/*
 * Compute Cohen's kappa from a confusion matrix:
 *   (observed_accuracy - expected_accuracy) / (1 - expected_accuracy)
 *
 * Convention for zero denominator:
 * - if (1 - expected_accuracy) == 0, kappa is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total must be > 0
 * - observed and expected accuracy use magnitude-scaled count reductions
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_cohens_kappa(const top_matrix* mat,
                                      double* out_value);

/*
 * Compute Jaccard index (IoU) for one class from a confusion matrix:
 *   TP / (TP + FP + FN)
 *
 * Convention for zero denominator:
 * - if (TP + FP + FN) == 0, Jaccard is defined as 0.0
 * - selected row/column entries use exact signed integer accumulation in units
 *   of the smallest subnormal; raw counts need not fit in double, and TP is
 *   counted once. The final ratio uses separate mantissas and exponents.
 * - requires binary doubles with at most 64 significand bits; the union is
 *   exact, but the returned ratio is rounded floating-point arithmetic
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_jaccard_for_class(const top_matrix* mat,
                                           size_t class_index,
                                           double* out_value);

/*
 * Compute macro-averaged Jaccard across all classes:
 *   mean_c Jaccard(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_jaccard(const top_matrix* mat,
                                       double* out_value);

/*
 * Compute weighted Jaccard across all classes:
 * Support and finite weighted-term sums use independent compensation.
 * Finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation; nonfinite class metrics retain propagation.
 *   sum_c support(c) * Jaccard(c) / total_support
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_jaccard(const top_matrix* mat,
                                          double* out_value);

/*
 * Compute Fowlkes-Mallows index for one class from a confusion matrix:
 *   sqrt(precision * recall)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - finite metric fractions are multiplied with binary exponents kept separate
 *   through the square root, retaining geometric means across wide metric ranges
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_fowlkes_mallows_for_class(const top_matrix* mat,
                                                   size_t class_index,
                                                   double* out_value);

/*
 * Compute macro-averaged Fowlkes-Mallows across all classes:
 *   mean_c FM(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_fowlkes_mallows(const top_matrix* mat,
                                               double* out_value);

/*
 * Compute weighted Fowlkes-Mallows across all classes:
 *   sum_c support(c) * FM(c) / total_support
 * Support and finite weighted-term sums use independent compensation;
 * finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation. Nonfinite class metrics retain propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_fowlkes_mallows(const top_matrix* mat,
                                                  double* out_value);

/*
 * Compute micro-averaged Jaccard across all classes:
 *   sum_c TP(c) / (sum_c TP(c) + sum_c FP(c) + sum_c FN(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro Jaccard is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - entries are scaled before compensated reduction; denominator counts
 *   diagonal entries once and off-diagonal entries twice, without raw counts
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_jaccard(const top_matrix* mat,
                                       double* out_value);

/*
 * Compute micro-averaged Fowlkes-Mallows across all classes:
 *   sqrt(micro_precision * micro_recall)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - micro precision equals micro recall; the finite result is |micro_precision|
 *   without duplicate reductions or product arithmetic
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_fowlkes_mallows(const top_matrix* mat,
                                               double* out_value);

/*
 * Compute Dice coefficient for one class from a confusion matrix:
 *   2 * TP / (2 * TP + FP + FN)
 *
 * Convention for zero denominator:
 * - if denominator == 0, Dice is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - selected row/column entries are scaled before compensated denominator
 *   reduction; raw FP/FN counts need not be representable and TP contributes twice
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_dice_for_class(const top_matrix* mat,
                                        size_t class_index,
                                        double* out_value);

/*
 * Compute macro-averaged Dice across all classes:
 *   mean_c Dice(c)
 * Finite class scores use scaled, compensated averaging; nonfinite derived
 * scores retain ordinary accumulation/propagation semantics.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_dice(const top_matrix* mat,
                                    double* out_value);

/*
 * Compute weighted Dice across all classes:
 * Support and finite weighted-term sums use independent compensation.
 * Finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation; nonfinite class metrics retain propagation.
 *   sum_c support(c) * Dice(c) / total_support
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_dice(const top_matrix* mat,
                                       double* out_value);

/*
 * Compute micro-averaged Dice across all classes:
 *   2 * sum_c TP(c) / (2 * sum_c TP(c) + sum_c FP(c) + sum_c FN(c))
 *
 * Convention for zero denominator:
 * - if denominator == 0, micro Dice is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - uses micro precision's scaled, compensated diagonal/total reduction;
 *   summed FP equals summed FN, so the factor of two cancels
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_dice(const top_matrix* mat,
                                    double* out_value);

/*
 * Compute class prevalence from a confusion matrix:
 *   (TP + FN) / total
 *
 * Convention:
 * - this is the actual prevalence of the class
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - total must be > 0
 * - row and total counts use separate compensated sums in a shared scaled domain
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_prevalence_for_class(const top_matrix* mat,
                                              size_t class_index,
                                              double* out_value);

/*
 * Compute detection rate for one class:
 *   TP / total
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - total must be > 0
 * - TP and total are evaluated in a shared magnitude-scaled domain
 * - the total uses compensated summation to retain cancellation residuals
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_detection_rate_for_class(const top_matrix* mat,
                                                  size_t class_index,
                                                  double* out_value);

/*
 * Compute detection prevalence for one class:
 *   (TP + FP) / total
 *
 * Convention:
 * - this is the predicted prevalence of the class
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - total must be > 0
 * - column and total counts use separate compensated sums in a shared scaled domain
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_detection_prevalence_for_class(const top_matrix* mat,
                                                        size_t class_index,
                                                        double* out_value);

/*
 * Compute macro-averaged class prevalence across all classes:
 *   mean_c prevalence(c)
 * For a positive matrix total this is exactly 1 / class_count. The total is
 * validated with scaled, compensated summation; individual ratios are not formed.
 * A nonpositive total is rejected without changing out_value.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_prevalence(const top_matrix* mat,
                                          double* out_value);

/*
 * Compute macro-averaged detection rate across all classes:
 *   mean_c detection_rate(c)
 * Uses compensated scaled trace/total reductions and exponent-aware division
 * by total and class_count; individual class ratios are not materialized.
 * A nonpositive matrix total is rejected without changing out_value.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_detection_rate(const top_matrix* mat,
                                              double* out_value);

/*
 * Compute macro-averaged detection prevalence across all classes:
 *   mean_c detection_prevalence(c)
 * For a positive matrix total this is 1 / class_count. Delegates to macro
 * prevalence's scaled, compensated total validation and partition identity.
 * A nonpositive total is rejected without changing out_value.
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_macro_detection_prevalence(const top_matrix* mat,
                                                    double* out_value);

/*
 * Compute weighted detection rate across all classes:
 *   sum_c support(c) * detection_rate(c) / total_support
 * Support and finite weighted-term sums use independent compensation.
 * Finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation; nonfinite class metrics retain propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_detection_rate(const top_matrix* mat,
                                                 double* out_value);

/*
 * Compute weighted detection prevalence across all classes:
 *   sum_c support(c) * detection_prevalence(c) / total_support
 * Support and finite weighted-term sums use independent compensation.
 * Finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation; nonfinite class metrics retain propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_detection_prevalence(const top_matrix* mat,
                                                       double* out_value);

/*
 * Compute weighted class prevalence across all classes:
 *   sum_c support(c) * prevalence(c) / total_support
 * Support and finite weighted-term sums use independent compensation.
 * Finite metrics with nonfinite sums or subnormal/zero-rounded products use
 * exponent-aligned recomputation; nonfinite class metrics retain propagation.
 *
 * Support convention:
 * - support(c) is the row sum for class c (actual count)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total support must be > 0
 * - supports are formed in a shared entry-scaled domain before weighted
 *   accumulation, without materializing overflowing row sums
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_weighted_prevalence(const top_matrix* mat,
                                             double* out_value);

/*
 * Compute micro-averaged prevalence across all classes in one-vs-rest form:
 *   sum_c (TP(c) + FN(c)) / (num_classes * total)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total must be > 0
 * - aggregate counts use a shared magnitude-scaled domain
 * - the class-count division is applied after the aggregate ratio
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_prevalence(const top_matrix* mat,
                                          double* out_value);

/*
 * Compute micro-averaged detection rate across all classes in one-vs-rest form:
 *   sum_c TP(c) / (num_classes * total)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total must be > 0
 * - aggregate counts use a shared magnitude-scaled domain
 * - the class-count division is applied after the TP/total ratio
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_detection_rate(const top_matrix* mat,
                                              double* out_value);

/*
 * Compute micro-averaged detection prevalence across all classes in one-vs-rest form:
 *   sum_c (TP(c) + FP(c)) / (num_classes * total)
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 * - empty matrix is rejected
 * - total must be > 0
 * - aggregate counts use a shared magnitude-scaled domain
 * - the class-count division is applied after the predicted/total ratio
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_micro_detection_prevalence(const top_matrix* mat,
                                                    double* out_value);

/*
 * Compute class lift from a confusion matrix:
 *   precision(class) / prevalence(class)
 *
 * Convention for zero denominator:
 * - if prevalence(class) == 0, lift is defined as 0.0
 *
 * Rules:
 * - mat must be valid
 * - mat must be square
 * - class_index must be in range
 * - out_value must be non-NULL
 * - out_value must not overlap the matrix object or its data
 * - all entries must be finite
 *
 * Returns 1 on success, 0 on failure.
 */
int top_matrix_confusion_lift_for_class(const top_matrix* mat,
                                        size_t class_index,
                                        double* out_value);
#endif


