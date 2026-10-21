#include <stdio.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "top_matrix.h"
#include "top_matrix_test.h"
#include "ml_console.h"
#include "top_vector.h"

static ml_status test_jaccard_normalization_underflow(void) {
    double entries[9] = {2.0, 2.0, 0.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    top_matrix mat;
    double value;
    const double tiny = nextafter(0.0, 1.0);

    mat.rows = 3;
    mat.cols = 3;
    mat.data = entries;
    entries[6] = tiny;
    if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
        !isinf(value) || value < 0.0) {
        return ML_STATUS_ERROR;
    }
    entries[6] = -tiny;
    if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
        !isinf(value) || value > 0.0) {
        return ML_STATUS_ERROR;
    }
    entries[6] = 0.0;
    if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) || value != 0.0) {
        return ML_STATUS_ERROR;
    }
    /* Both TP and a second contribution vanish when divided by two.
     * Their exact ratio after cancellation is tiny / (2*tiny) = 1/2. */
    entries[0] = tiny;
    entries[3] = -2.0;
    entries[6] = tiny;
    if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) || value != 0.5) {
        return ML_STATUS_ERROR;
    }
    entries[1] = 4.0;
    entries[3] = -4.0;
    entries[2] = 3.0 * tiny;
    entries[6] = 0.0;
    if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) || value != 0.25) {
        return ML_STATUS_ERROR;
    }
    /* Check signed tiny ratios around two exactly cancelling large values,
     * including carries, borrows, both denominator signs, and exact zero. */
    {
        const double scales[] = {4.0, 1e308};
        size_t scale_index;
        int a;
        int b;
        int c;
        for (scale_index = 0; scale_index < 2u; ++scale_index) {
            entries[1] = scales[scale_index];
            entries[3] = -scales[scale_index];
            for (a = -4; a <= 4; ++a) {
                for (b = -4; b <= 4; ++b) {
                    for (c = -4; c <= 4; ++c) {
                        const double expected = a + b + c == 0 ? 0.0 : (double)a / (a + b + c);
                        entries[0] = a * tiny;
                        entries[2] = b * tiny;
                        entries[6] = c * tiny;
                        if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
                            !isfinite(value) || fabs(value - expected) > 8.0 * DBL_EPSILON) {
                            return ML_STATUS_ERROR;
                        }
                    }
                }
            }
        }
    }
    /* Mixed zero-rounded and nonzero subnormal normalized entries must
     * cancel together. The raw union here is exactly zero. */
    {
        double mixed[16] = {2.0, 2.0, tiny, 3.0 * tiny,
                            -4.0, 0.0, 0.0, 0.0,
                            -4.0 * tiny, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0};
        mat.rows = 4;
        mat.cols = 4;
        mat.data = mixed;
        if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) || value != 0.0) {
            return ML_STATUS_ERROR;
        }
        mixed[8] = -3.0 * tiny;
        if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
            !isinf(value) || value < 0.0) {
            return ML_STATUS_ERROR;
        }
        mixed[8] = -5.0 * tiny;
        if (!top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
            !isinf(value) || value > 0.0) {
            return ML_STATUS_ERROR;
        }
    }
    return ML_STATUS_OK;
}

ml_status top_run_matrix_tests(void) {
    top_matrix mat;
    top_matrix src;
    top_matrix dst;
    top_matrix trans;
    top_matrix product;
    top_vector vec_in;
    top_vector vec_out;
    double value;
    double* original_data;
    size_t row_index;
    size_t col_index;
    size_t count_value;


    ml_print_separator();
    printf("Running top_matrix tests...\n");
    ml_print_separator();

    if (test_jaccard_normalization_underflow() != ML_STATUS_OK) {
        ml_print_test_summary("top_matrix jaccard normalization underflow", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 1: deterministic empty state
     */
    top_matrix_set_empty(&mat);
    if (mat.rows != 0 || mat.cols != 0 || mat.data != NULL || !top_matrix_is_valid(&mat)) {
        ml_print_test_summary("top_matrix empty-state contract", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    mat.rows = 1u;
    mat.cols = 1u;
    mat.data = (double*)&mat;
    if (top_matrix_is_valid(&mat)) {
        ml_print_test_summary("top_matrix validity rejects self-owned metadata", ML_STATUS_ERROR);
        top_matrix_set_empty(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_set_empty(&mat);

    /*
     * Test 2: create
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (mat.rows != 2 || mat.cols != 3 || mat.data == NULL || !top_matrix_is_valid(&mat)) {
        ml_print_test_summary("top_matrix post-create validity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 3: fill
     */
    if (!top_matrix_fill(&mat, 7.5)) {
        ml_print_test_summary("top_matrix fill", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 7.5) {
        ml_print_test_summary("top_matrix fill verification (0,0)", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 1, 2, &value) || value != 7.5) {
        ml_print_test_summary("top_matrix fill verification (1,2)", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 4: set/get
     */
    if (!top_matrix_set(&mat, 1, 1, 99.0)) {
        ml_print_test_summary("top_matrix set", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 1, 1, &value) || value != 99.0) {
        ml_print_test_summary("top_matrix get", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_get(&mat, 1, 1, &mat.data[0]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 7.5 || mat.data[4] != 99.0) {
        ml_print_test_summary("top_matrix get data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_get(&mat, 1, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix get object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 5: bounds rejection
     */
    if (top_matrix_set(&mat, 2, 0, 1.0)) {
        ml_print_test_summary("top_matrix row bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_set(&mat, 0, 3, 1.0)) {
        ml_print_test_summary("top_matrix col bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_get(&mat, 2, 0, &value)) {
        ml_print_test_summary("top_matrix get row bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_get(&mat, 0, 3, &value)) {
        ml_print_test_summary("top_matrix get col bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 6: invalid zero-dimension rejection
     */
    memset(&mat, 0xA5, sizeof(mat));
    if (top_matrix_create(&mat, 0, 3) ||
        mat.rows != 0u || mat.cols != 0u || mat.data != NULL || !top_matrix_is_valid(&mat)) {
        ml_print_test_summary("top_matrix invalid zero-dimension rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    mat.rows = SIZE_MAX;
    mat.cols = 2u;
    if (top_matrix_is_valid(&mat)) {
        ml_print_test_summary("top_matrix validity rejects element overflow", ML_STATUS_ERROR);
        mat.rows = 2u;
        mat.cols = 3u;
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    mat.rows = 2u;
    mat.cols = 3u;

    memset(&mat, 0xA5, sizeof(mat));
    if (top_matrix_create(&mat, SIZE_MAX, 2u) ||
        mat.rows != 0u || mat.cols != 0u || mat.data != NULL || !top_matrix_is_valid(&mat)) {
        ml_print_test_summary("top_matrix overflow leaves empty state", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 7: empty create is valid
     */
    if (!top_matrix_create(&mat, 0, 0)) {
        ml_print_test_summary("top_matrix empty create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (mat.rows != 0 || mat.cols != 0 || mat.data != NULL || !top_matrix_is_valid(&mat)) {
        ml_print_test_summary("top_matrix empty create verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 8: destroy returns deterministic empty state
     */
    if (!top_matrix_create(&mat, 1, 1)) {
        ml_print_test_summary("top_matrix destroy setup create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (mat.rows != 0 || mat.cols != 0 || mat.data != NULL || !top_matrix_is_valid(&mat)) {
        ml_print_test_summary("top_matrix destroy empty-state restore", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

        /*
     * Test 9: same-shape + equal
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix same-shape src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix same-shape dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_same_shape(&src, &dst)) {
        ml_print_test_summary("top_matrix same-shape success", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&src, 3.0) || !top_matrix_fill(&dst, 3.0)) {
        ml_print_test_summary("top_matrix equal setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_equal(&src, &dst)) {
        ml_print_test_summary("top_matrix equal success", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&dst, 1, 1, 99.0)) {
        ml_print_test_summary("top_matrix equal mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_equal(&src, &dst)) {
        ml_print_test_summary("top_matrix equal rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 10: copy
     */
    if (!top_matrix_create(&src, 2, 3)) {
        ml_print_test_summary("top_matrix copy src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 3)) {
        ml_print_test_summary("top_matrix copy dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 2.0) ||
        !top_matrix_set(&src, 0, 2, 3.0) ||
        !top_matrix_set(&src, 1, 0, 4.0) ||
        !top_matrix_set(&src, 1, 1, 5.0) ||
        !top_matrix_set(&src, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix copy src setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_copy(&dst, &src)) {
        ml_print_test_summary("top_matrix copy", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_equal(&src, &dst)) {
        ml_print_test_summary("top_matrix copy verification", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 11: clone
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix clone src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 11.0) ||
        !top_matrix_set(&src, 0, 1, 22.0) ||
        !top_matrix_set(&src, 1, 0, 33.0) ||
        !top_matrix_set(&src, 1, 1, 44.0)) {
        ml_print_test_summary("top_matrix clone src setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&dst);

    if (!top_matrix_clone(&dst, &src)) {
        ml_print_test_summary("top_matrix clone", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_equal(&src, &dst)) {
        ml_print_test_summary("top_matrix clone equality", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&dst, 1, 0, 999.0)) {
        ml_print_test_summary("top_matrix clone independence mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&src, 1, 0, &value) || value != 33.0) {
        ml_print_test_summary("top_matrix clone independence", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&dst);

    /* Distinct owners that claim the same allocation must be rejected before
     * clone destroys dst and invalidates src's storage. */
    dst = src;
    original_data = src.data;
    if (top_matrix_clone(&dst, &src) || !top_matrix_is_valid(&src) ||
        src.data != original_data || src.data[0] != 11.0 ||
        src.data[2] != 33.0) {
        ml_print_test_summary("top_matrix clone shared-owner rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&dst);

    /* Invalid destination metadata must be rejected without being passed to
     * destroy/free or replacing any field. */
    dst.rows = 1u;
    dst.cols = 1u;
    dst.data = NULL;
    if (top_matrix_clone(&dst, &src) ||
        dst.rows != 1u || dst.cols != 1u || dst.data != NULL ||
        !top_matrix_is_valid(&src) || src.data != original_data) {
        ml_print_test_summary("top_matrix clone invalid-dst rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&dst);
    top_matrix_destroy(&src);

    /*
     * Test 12: swap
     */
    if (!top_matrix_create(&src, 1, 3)) {
        ml_print_test_summary("top_matrix swap src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 1)) {
        ml_print_test_summary("top_matrix swap dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 7.0) ||
        !top_matrix_set(&src, 0, 1, 8.0) ||
        !top_matrix_set(&src, 0, 2, 9.0) ||
        !top_matrix_set(&dst, 0, 0, 5.0) ||
        !top_matrix_set(&dst, 1, 0, 6.0)) {
        ml_print_test_summary("top_matrix swap setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_swap(&src, &dst)) {
        ml_print_test_summary("top_matrix swap", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (src.rows != 2 || src.cols != 1 || dst.rows != 1 || dst.cols != 3) {
        ml_print_test_summary("top_matrix swap shape exchange", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&src, 0, 0, &value) || value != 5.0) {
        ml_print_test_summary("top_matrix swap src (0,0)", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&src, 1, 0, &value) || value != 6.0) {
        ml_print_test_summary("top_matrix swap src (1,0)", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&dst, 0, 0, &value) || value != 7.0) {
        ml_print_test_summary("top_matrix swap dst (0,0)", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&dst, 0, 1, &value) || value != 8.0) {
        ml_print_test_summary("top_matrix swap dst (0,1)", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&dst, 0, 2, &value) || value != 9.0) {
        ml_print_test_summary("top_matrix swap dst (0,2)", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 13: mismatched-shape rejection
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix mismatch src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 3)) {
        ml_print_test_summary("top_matrix mismatch dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_same_shape(&src, &dst)) {
        ml_print_test_summary("top_matrix mismatch same-shape rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_copy(&dst, &src)) {
        ml_print_test_summary("top_matrix mismatch copy rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_equal(&src, &dst)) {
        ml_print_test_summary("top_matrix mismatch equal rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

        /*
     * Test 14: zero
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix zero create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0)) {
        ml_print_test_summary("top_matrix zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix zero", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix zero verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 15: scale
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix scale create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 0.5)) {
        ml_print_test_summary("top_matrix scale setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_scale(&mat, 0.5)) {
        ml_print_test_summary("top_matrix scale", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != -0.5 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 0.25) {
        ml_print_test_summary("top_matrix scale verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 16: add_inplace
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix add src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix add dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 2.0) ||
        !top_matrix_set(&src, 1, 0, 3.0) ||
        !top_matrix_set(&src, 1, 1, 4.0) ||
        !top_matrix_set(&dst, 0, 0, 10.0) ||
        !top_matrix_set(&dst, 0, 1, 20.0) ||
        !top_matrix_set(&dst, 1, 0, 30.0) ||
        !top_matrix_set(&dst, 1, 1, 40.0)) {
        ml_print_test_summary("top_matrix add setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_add_inplace(&dst, &src)) {
        ml_print_test_summary("top_matrix add", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&dst, 0, 0, &value) || value != 11.0 ||
        !top_matrix_get(&dst, 0, 1, &value) || value != 22.0 ||
        !top_matrix_get(&dst, 1, 0, &value) || value != 33.0 ||
        !top_matrix_get(&dst, 1, 1, &value) || value != 44.0) {
        ml_print_test_summary("top_matrix add verification", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 17: sub_inplace
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix sub src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix sub dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 2.0) ||
        !top_matrix_set(&src, 1, 0, 3.0) ||
        !top_matrix_set(&src, 1, 1, 4.0) ||
        !top_matrix_set(&dst, 0, 0, 10.0) ||
        !top_matrix_set(&dst, 0, 1, 20.0) ||
        !top_matrix_set(&dst, 1, 0, 30.0) ||
        !top_matrix_set(&dst, 1, 1, 40.0)) {
        ml_print_test_summary("top_matrix sub setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_sub_inplace(&dst, &src)) {
        ml_print_test_summary("top_matrix sub", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&dst, 0, 0, &value) || value != 9.0 ||
        !top_matrix_get(&dst, 0, 1, &value) || value != 18.0 ||
        !top_matrix_get(&dst, 1, 0, &value) || value != 27.0 ||
        !top_matrix_get(&dst, 1, 1, &value) || value != 36.0) {
        ml_print_test_summary("top_matrix sub verification", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 18: transpose
     */
    if (!top_matrix_create(&src, 2, 3)) {
        ml_print_test_summary("top_matrix transpose src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 2.0) ||
        !top_matrix_set(&src, 0, 2, 3.0) ||
        !top_matrix_set(&src, 1, 0, 4.0) ||
        !top_matrix_set(&src, 1, 1, 5.0) ||
        !top_matrix_set(&src, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix transpose setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&trans);

    if (!top_matrix_transpose(&trans, &src)) {
        ml_print_test_summary("top_matrix transpose", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (trans.rows != 3 || trans.cols != 2) {
        ml_print_test_summary("top_matrix transpose shape", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&trans);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&trans, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&trans, 1, 0, &value) || value != 2.0 ||
        !top_matrix_get(&trans, 2, 0, &value) || value != 3.0 ||
        !top_matrix_get(&trans, 0, 1, &value) || value != 4.0 ||
        !top_matrix_get(&trans, 1, 1, &value) || value != 5.0 ||
        !top_matrix_get(&trans, 2, 1, &value) || value != 6.0) {
        ml_print_test_summary("top_matrix transpose verification", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&trans);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_transpose(&src, &src)) {
        ml_print_test_summary("top_matrix transpose self rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&trans);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&trans);

    /* A distinct destination claiming the source allocation must be rejected
     * before transpose destroys it. */
    trans = src;
    original_data = src.data;
    if (top_matrix_transpose(&trans, &src) || !top_matrix_is_valid(&src) ||
        src.data != original_data || src.data[0] != 1.0 ||
        src.data[5] != 6.0) {
        ml_print_test_summary("top_matrix transpose shared-owner rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&trans);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&trans);
    trans.rows = 1u;
    trans.cols = 1u;
    trans.data = NULL;
    if (top_matrix_transpose(&trans, &src) ||
        trans.rows != 1u || trans.cols != 1u || trans.data != NULL ||
        !top_matrix_is_valid(&src) || src.data != original_data) {
        ml_print_test_summary("top_matrix transpose invalid-dst rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&trans);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&trans);
    top_matrix_destroy(&src);

    /*
     * Test 19: add/sub shape rejection
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix add-sub mismatch src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 3)) {
        ml_print_test_summary("top_matrix add-sub mismatch dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_add_inplace(&src, &dst)) {
        ml_print_test_summary("top_matrix add mismatch rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_sub_inplace(&src, &dst)) {
        ml_print_test_summary("top_matrix sub mismatch rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

        /*
     * Test 20: row_fill
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix row-fill create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix row-fill zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_fill(&mat, 1, 7.0)) {
        ml_print_test_summary("top_matrix row-fill", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 2, 2, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix row-fill verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_fill(&mat, 99, 1.0)) {
        ml_print_test_summary("top_matrix row-fill bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 21: col_fill
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix col-fill create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix col-fill zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_fill(&mat, 2, 5.0)) {
        ml_print_test_summary("top_matrix col-fill", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 2, &value) || value != 5.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 5.0 ||
        !top_matrix_get(&mat, 2, 2, &value) || value != 5.0 ||
        !top_matrix_get(&mat, 0, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix col-fill verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_fill(&mat, 99, 1.0)) {
        ml_print_test_summary("top_matrix col-fill bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 22: row_sum
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix row-sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix row-sum setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_sum(&mat, 0, &value) || value != 6.0) {
        ml_print_test_summary("top_matrix row-sum row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_sum(&mat, 1, &value) || value != 15.0) {
        ml_print_test_summary("top_matrix row-sum row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_sum(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix row-sum bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_sum(&mat, 0, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != 5.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix row-sum data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_sum(&mat, 0, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-sum object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_set(&mat, 0, 2, -1e308) ||
        !top_matrix_row_sum(&mat, 0, &value) || value != 1e308) {
        ml_print_test_summary("top_matrix row-sum cancellation stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 23: col_sum
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix col-sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix col-sum setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_sum(&mat, 0, &value) || value != 5.0) {
        ml_print_test_summary("top_matrix col-sum col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_sum(&mat, 2, &value) || value != 9.0) {
        ml_print_test_summary("top_matrix col-sum col 2", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_sum(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix col-sum bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_sum(&mat, 0, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != 5.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix col-sum data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_sum(&mat, 0, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-sum object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 1) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 0, 1e308) ||
        !top_matrix_set(&mat, 2, 0, -1e308) ||
        !top_matrix_col_sum(&mat, 0, &value) || value != 1e308) {
        ml_print_test_summary("top_matrix col-sum cancellation stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 24: matvec_mul
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix matvec create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix matvec setup matrix", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&vec_in, 3)) {
        ml_print_test_summary("top_matrix matvec setup input create", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec_in, 0, 10.0) ||
        !top_vector_set(&vec_in, 1, 20.0) ||
        !top_vector_set(&vec_in, 2, 30.0)) {
        ml_print_test_summary("top_matrix matvec setup input values", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    top_vector_set_empty(&vec_out);

    if (!top_matrix_matvec_mul(&vec_out, &mat, &vec_in)) {
        ml_print_test_summary("top_matrix matvec", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (vec_out.length != 2) {
        ml_print_test_summary("top_matrix matvec output length", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec_out, 0, &value) || value != 140.0) {
        ml_print_test_summary("top_matrix matvec output index 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec_out, 1, &value) || value != 320.0) {
        ml_print_test_summary("top_matrix matvec output index 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec_out);

    original_data = vec_in.data;
    if (top_matrix_matvec_mul(&vec_in, &mat, &vec_in) ||
        !top_vector_is_valid(&vec_in) || vec_in.data != original_data ||
        vec_in.length != 3u || vec_in.data[0] != 10.0 ||
        vec_in.data[2] != 30.0) {
        ml_print_test_summary("top_matrix matvec input-alias rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /* Cross-type shared ownership must not let destination destruction free
     * the matrix input's allocation. */
    vec_out.length = mat.rows * mat.cols;
    vec_out.data = mat.data;
    original_data = mat.data;
    if (top_matrix_matvec_mul(&vec_out, &mat, &vec_in) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix matvec shared-matrix rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&vec_out);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec_out);

    vec_out.length = 1u;
    vec_out.data = NULL;
    if (top_matrix_matvec_mul(&vec_out, &mat, &vec_in) ||
        vec_out.length != 1u || vec_out.data != NULL ||
        !top_matrix_is_valid(&mat) || !top_vector_is_valid(&vec_in)) {
        ml_print_test_summary("top_matrix matvec invalid-dst rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&vec_out);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec_out);

    if (!top_vector_create(&vec_out, 2)) {
        ml_print_test_summary("top_matrix matvec mismatch input create", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_matvec_mul(&vec_out, &mat, &vec_out)) {
        ml_print_test_summary("top_matrix matvec shape rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_set(&mat, 0, 2, -1e308) ||
        !top_vector_fill(&vec_in, 1.0) ||
        !top_matrix_matvec_mul(&vec_out, &mat, &vec_in) ||
        !top_vector_get(&vec_out, 0, &value) || value != 1e308 ||
        !top_vector_get(&vec_out, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix matvec cancellation stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    top_vector_destroy(&vec_in);
    top_vector_destroy(&vec_out);

        /*
     * Test 25: matrix_sum
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix sum setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_sum(&mat, &value) || value != 21.0) {
        ml_print_test_summary("top_matrix sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_sum(&mat, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != 5.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix sum data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_sum(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix sum object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_set(&mat, 0, 2, -1e308) ||
        !top_matrix_set(&mat, 1, 0, -1e308) ||
        !top_matrix_sum(&mat, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix sum cancellation stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_sum(&mat, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix sum empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 26: row_max
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix row-max create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 9.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix row-max setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_max(&mat, 0, &value) || value != 9.0) {
        ml_print_test_summary("top_matrix row-max row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_max(&mat, 1, &value) || value != 6.0) {
        ml_print_test_summary("top_matrix row-max row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_max(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix row-max bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_max(&mat, 0, &mat.data[0]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 9.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != 5.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix row-max data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_max(&mat, 0, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-max object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 27: row_min
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix row-min create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 9.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, -5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix row-min setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_min(&mat, 0, &value) || value != 1.0) {
        ml_print_test_summary("top_matrix row-min row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_min(&mat, 1, &value) || value != -5.0) {
        ml_print_test_summary("top_matrix row-min row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_min(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix row-min bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_min(&mat, 1, &mat.data[5]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 9.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != -5.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix row-min data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_min(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-min object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 28: col_max
     */
    if (!top_matrix_create(&mat, 3, 2)) {
        ml_print_test_summary("top_matrix col-max create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 9.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 2, 0, 3.0) ||
        !top_matrix_set(&mat, 2, 1, 6.0)) {
        ml_print_test_summary("top_matrix col-max setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_max(&mat, 0, &value) || value != 9.0) {
        ml_print_test_summary("top_matrix col-max col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_max(&mat, 1, &value) || value != 6.0) {
        ml_print_test_summary("top_matrix col-max col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_max(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix col-max bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_max(&mat, 0, &mat.data[3]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 || mat.data[2] != 9.0 ||
        mat.data[3] != 5.0 || mat.data[4] != 3.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix col-max data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_max(&mat, 0, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-max object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 29: col_min
     */
    if (!top_matrix_create(&mat, 3, 2)) {
        ml_print_test_summary("top_matrix col-min create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, -9.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 2, 0, 3.0) ||
        !top_matrix_set(&mat, 2, 1, -6.0)) {
        ml_print_test_summary("top_matrix col-min setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_min(&mat, 0, &value) || value != -9.0) {
        ml_print_test_summary("top_matrix col-min col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_min(&mat, 1, &value) || value != -6.0) {
        ml_print_test_summary("top_matrix col-min col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_min(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix col-min bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_min(&mat, 1, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 || mat.data[2] != -9.0 ||
        mat.data[3] != 5.0 || mat.data[4] != 3.0 || mat.data[5] != -6.0) {
        ml_print_test_summary("top_matrix col-min data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_min(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-min object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 30: is_square
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix is-square create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_is_square(&mat)) {
        ml_print_test_summary("top_matrix is-square true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix is-square nonsquare create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_is_square(&mat)) {
        ml_print_test_summary("top_matrix is-square false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_is_square(&mat)) {
        ml_print_test_summary("top_matrix is-square empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 31: fill_diagonal
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix fill-diagonal create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix fill-diagonal zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill_diagonal(&mat, 7.0)) {
        ml_print_test_summary("top_matrix fill-diagonal", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 2, 2, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 2, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix fill-diagonal verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix fill-diagonal nonsquare create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_fill_diagonal(&mat, 1.0)) {
        ml_print_test_summary("top_matrix fill-diagonal nonsquare rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 32: trace
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix trace create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0) ||
        !top_matrix_set(&mat, 2, 0, 7.0) ||
        !top_matrix_set(&mat, 2, 1, 8.0) ||
        !top_matrix_set(&mat, 2, 2, 9.0)) {
        ml_print_test_summary("top_matrix trace setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_trace(&mat, &value) || value != 15.0) {
        ml_print_test_summary("top_matrix trace", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_trace(&mat, &mat.data[8]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[4] != 5.0 || mat.data[8] != 9.0) {
        ml_print_test_summary("top_matrix trace data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_trace(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix trace object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, -1e308) ||
        !top_matrix_trace(&mat, &value) || value != 1e308) {
        ml_print_test_summary("top_matrix trace cancellation stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_trace(&mat, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix trace empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix trace nonsquare create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_trace(&mat, &value)) {
        ml_print_test_summary("top_matrix trace nonsquare rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 33: identity_inplace
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix identity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 9.0)) {
        ml_print_test_summary("top_matrix identity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_identity_inplace(&mat)) {
        ml_print_test_summary("top_matrix identity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 2, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_matrix identity verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix identity nonsquare create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_identity_inplace(&mat)) {
        ml_print_test_summary("top_matrix identity nonsquare rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 34: matmul
     */
    if (!top_matrix_create(&src, 2, 3)) {
        ml_print_test_summary("top_matrix matmul src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 3, 2)) {
        ml_print_test_summary("top_matrix matmul dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 2.0) ||
        !top_matrix_set(&src, 0, 2, 3.0) ||
        !top_matrix_set(&src, 1, 0, 4.0) ||
        !top_matrix_set(&src, 1, 1, 5.0) ||
        !top_matrix_set(&src, 1, 2, 6.0) ||
        !top_matrix_set(&dst, 0, 0, 7.0) ||
        !top_matrix_set(&dst, 0, 1, 8.0) ||
        !top_matrix_set(&dst, 1, 0, 9.0) ||
        !top_matrix_set(&dst, 1, 1, 10.0) ||
        !top_matrix_set(&dst, 2, 0, 11.0) ||
        !top_matrix_set(&dst, 2, 1, 12.0)) {
        ml_print_test_summary("top_matrix matmul setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&product);

    if (!top_matrix_matmul(&product, &src, &dst)) {
        ml_print_test_summary("top_matrix matmul", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (product.rows != 2 || product.cols != 2) {
        ml_print_test_summary("top_matrix matmul shape", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        top_matrix_destroy(&product);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&product, 0, 0, &value) || value != 58.0 ||
        !top_matrix_get(&product, 0, 1, &value) || value != 64.0 ||
        !top_matrix_get(&product, 1, 0, &value) || value != 139.0 ||
        !top_matrix_get(&product, 1, 1, &value) || value != 154.0) {
        ml_print_test_summary("top_matrix matmul verification", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        top_matrix_destroy(&product);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&product);

    if (top_matrix_matmul(&src, &src, &dst)) {
        ml_print_test_summary("top_matrix matmul alias rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_matmul(&dst, &src, &dst) ||
        !top_matrix_is_valid(&dst) || dst.data[0] != 7.0 ||
        dst.data[5] != 12.0) {
        ml_print_test_summary("top_matrix matmul rhs-alias rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    product = src;
    original_data = src.data;
    if (top_matrix_matmul(&product, &src, &dst) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[5] != 6.0) {
        ml_print_test_summary("top_matrix matmul shared-owner rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&product);
        return ML_STATUS_ERROR;
    }
    top_matrix_set_empty(&product);

    product.rows = 1u;
    product.cols = 1u;
    product.data = NULL;
    if (top_matrix_matmul(&product, &src, &dst) ||
        product.rows != 1u || product.cols != 1u || product.data != NULL ||
        !top_matrix_is_valid(&src) || !top_matrix_is_valid(&dst)) {
        ml_print_test_summary("top_matrix matmul invalid-dst rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&product);
        return ML_STATUS_ERROR;
    }
    top_matrix_set_empty(&product);

    if (!top_matrix_fill(&src, 0.0) ||
        !top_matrix_fill(&dst, 0.0) ||
        !top_matrix_set(&src, 0, 0, 1e308) ||
        !top_matrix_set(&src, 0, 1, 1e308) ||
        !top_matrix_set(&src, 0, 2, -1e308) ||
        !top_matrix_set(&dst, 0, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 2, 0, 1.0) ||
        !top_matrix_matmul(&product, &src, &dst) ||
        !top_matrix_get(&product, 0, 0, &value) || value != 1e308 ||
        !top_matrix_get(&product, 0, 1, &value) || value != 0.0 ||
        !top_matrix_get(&product, 1, 0, &value) || value != 0.0 ||
        !top_matrix_get(&product, 1, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix matmul cancellation stability", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        top_matrix_destroy(&product);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&product);

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    if (!top_matrix_create(&src, 2, 3)) {
        ml_print_test_summary("top_matrix matmul mismatch src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 4, 2)) {
        ml_print_test_summary("top_matrix matmul mismatch dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_matmul(&product, &src, &dst)) {
        ml_print_test_summary("top_matrix matmul mismatch rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        top_matrix_destroy(&product);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);
    top_matrix_destroy(&product);

        /*
     * Test 35: get_row
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix get-row create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix get-row setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_vector_set_empty(&vec_out);

    if (!top_matrix_get_row(&vec_out, &mat, 1)) {
        ml_print_test_summary("top_matrix get-row", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (vec_out.length != 3) {
        ml_print_test_summary("top_matrix get-row length", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec_out, 0, &value) || value != 4.0 ||
        !top_vector_get(&vec_out, 1, &value) || value != 5.0 ||
        !top_vector_get(&vec_out, 2, &value) || value != 6.0) {
        ml_print_test_summary("top_matrix get-row verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec_out);

    /* Cross-type shared ownership must be rejected before destination
     * destruction can free the matrix's allocation. */
    vec_out.length = mat.rows * mat.cols;
    vec_out.data = mat.data;
    original_data = mat.data;
    if (top_matrix_get_row(&vec_out, &mat, 0) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix get-row shared-owner rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&vec_out);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec_out);

    vec_out.length = 1u;
    vec_out.data = NULL;
    if (top_matrix_get_row(&vec_out, &mat, 0) ||
        vec_out.length != 1u || vec_out.data != NULL ||
        !top_matrix_is_valid(&mat) || mat.data != original_data) {
        ml_print_test_summary("top_matrix get-row invalid-dst rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&vec_out);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec_out);

    if (top_matrix_get_row(&vec_out, &mat, 99)) {
        ml_print_test_summary("top_matrix get-row bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    top_vector_destroy(&vec_out);

    /*
     * Test 36: get_col
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix get-col create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix get-col setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_vector_set_empty(&vec_out);

    if (!top_matrix_get_col(&vec_out, &mat, 1)) {
        ml_print_test_summary("top_matrix get-col", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (vec_out.length != 2) {
        ml_print_test_summary("top_matrix get-col length", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec_out, 0, &value) || value != 2.0 ||
        !top_vector_get(&vec_out, 1, &value) || value != 5.0) {
        ml_print_test_summary("top_matrix get-col verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec_out);

    /* Cross-type shared ownership must be rejected before destination
     * destruction can free the matrix's allocation. */
    vec_out.length = mat.rows * mat.cols;
    vec_out.data = mat.data;
    original_data = mat.data;
    if (top_matrix_get_col(&vec_out, &mat, 0) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix get-col shared-owner rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&vec_out);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec_out);

    vec_out.length = 1u;
    vec_out.data = NULL;
    if (top_matrix_get_col(&vec_out, &mat, 0) ||
        vec_out.length != 1u || vec_out.data != NULL ||
        !top_matrix_is_valid(&mat) || mat.data != original_data) {
        ml_print_test_summary("top_matrix get-col invalid-dst rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&vec_out);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec_out);

    if (top_matrix_get_col(&vec_out, &mat, 99)) {
        ml_print_test_summary("top_matrix get-col bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    top_vector_destroy(&vec_out);

    /*
     * Test 37: matrix_mean
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix mean create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix mean setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean(&mat, &value) || value != 3.5) {
        ml_print_test_summary("top_matrix mean", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_mean(&mat, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != 5.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix mean data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix mean object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_mean(&mat, &value) ||
        !isfinite(value) || value != 1e308) {
        ml_print_test_summary("top_matrix mean large-value stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (top_matrix_mean(&mat, &value)) {
        ml_print_test_summary("top_matrix mean empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 38: row_mean
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix row-mean create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix row-mean setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_mean(&mat, 0, &value) || value != 2.0) {
        ml_print_test_summary("top_matrix row-mean row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_mean(&mat, 1, &value) || value != 5.0) {
        ml_print_test_summary("top_matrix row-mean row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_mean(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix row-mean bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_mean(&mat, 1, &mat.data[3]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != 5.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix row-mean data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_mean(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-mean object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_row_mean(&mat, 0, &value) ||
        !isfinite(value) || value != 1e308) {
        ml_print_test_summary("top_matrix row-mean large-value stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 39: col_mean
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix col-mean create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix col-mean setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_mean(&mat, 0, &value) || value != 2.5) {
        ml_print_test_summary("top_matrix col-mean col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_mean(&mat, 2, &value) || value != 4.5) {
        ml_print_test_summary("top_matrix col-mean col 2", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_mean(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix col-mean bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_mean(&mat, 2, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != 5.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix col-mean data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_mean(&mat, 2, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-mean object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_col_mean(&mat, 0, &value) ||
        !isfinite(value) || value != 1e308) {
        ml_print_test_summary("top_matrix col-mean large-value stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 40: set_row
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix set-row create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix set-row zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&vec_in, 3)) {
        ml_print_test_summary("top_matrix set-row vector create", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec_in, 0, 7.0) ||
        !top_vector_set(&vec_in, 1, 8.0) ||
        !top_vector_set(&vec_in, 2, 9.0)) {
        ml_print_test_summary("top_matrix set-row vector setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set_row(&mat, 1, &vec_in)) {
        ml_print_test_summary("top_matrix set-row", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 1, 0, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 8.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 9.0) {
        ml_print_test_summary("top_matrix set-row verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec_in);

    if (!top_vector_create(&vec_in, 2)) {
        ml_print_test_summary("top_matrix set-row mismatch vector create", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_set_row(&mat, 0, &vec_in)) {
        ml_print_test_summary("top_matrix set-row length rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    top_vector_destroy(&vec_in);

    /*
     * Test 41: set_col
     */
    if (!top_matrix_create(&mat, 3, 2)) {
        ml_print_test_summary("top_matrix set-col create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix set-col zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&vec_in, 3)) {
        ml_print_test_summary("top_matrix set-col vector create", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec_in, 0, 1.0) ||
        !top_vector_set(&vec_in, 1, 2.0) ||
        !top_vector_set(&vec_in, 2, 3.0)) {
        ml_print_test_summary("top_matrix set-col vector setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set_col(&mat, 1, &vec_in)) {
        ml_print_test_summary("top_matrix set-col", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 1, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 2, 1, &value) || value != 3.0) {
        ml_print_test_summary("top_matrix set-col verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec_in);

    if (!top_vector_create(&vec_in, 2)) {
        ml_print_test_summary("top_matrix set-col mismatch vector create", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_set_col(&mat, 0, &vec_in)) {
        ml_print_test_summary("top_matrix set-col length rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    top_vector_destroy(&vec_in);

    /*
     * Test 42: swap_rows
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix swap-rows create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix swap-rows setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_swap_rows(&mat, 0, 1)) {
        ml_print_test_summary("top_matrix swap-rows", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 4.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 3.0) {
        ml_print_test_summary("top_matrix swap-rows verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_swap_rows(&mat, 0, 99)) {
        ml_print_test_summary("top_matrix swap-rows bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 43: swap_cols
     */
    if (!top_matrix_create(&mat, 3, 2)) {
        ml_print_test_summary("top_matrix swap-cols create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0) ||
        !top_matrix_set(&mat, 2, 0, 5.0) ||
        !top_matrix_set(&mat, 2, 1, 6.0)) {
        ml_print_test_summary("top_matrix swap-cols setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_swap_cols(&mat, 0, 1)) {
        ml_print_test_summary("top_matrix swap-cols", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 2, 1, &value) || value != 5.0) {
        ml_print_test_summary("top_matrix swap-cols verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_swap_cols(&mat, 0, 99)) {
        ml_print_test_summary("top_matrix swap-cols bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 44: is_symmetric
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix symmetric create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0) ||
        !top_matrix_set(&mat, 1, 2, 5.0) ||
        !top_matrix_set(&mat, 2, 0, 3.0) ||
        !top_matrix_set(&mat, 2, 1, 5.0) ||
        !top_matrix_set(&mat, 2, 2, 6.0)) {
        ml_print_test_summary("top_matrix symmetric setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_is_symmetric(&mat)) {
        ml_print_test_summary("top_matrix symmetric true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 2, 0, 99.0)) {
        ml_print_test_summary("top_matrix symmetric mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_is_symmetric(&mat)) {
        ml_print_test_summary("top_matrix symmetric false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_is_symmetric(&mat)) {
        ml_print_test_summary("top_matrix symmetric empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

        /*
     * Test 45: is_upper_triangular
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix upper-triangular create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0) ||
        !top_matrix_set(&mat, 1, 2, 5.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 6.0)) {
        ml_print_test_summary("top_matrix upper-triangular setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_is_upper_triangular(&mat)) {
        ml_print_test_summary("top_matrix upper-triangular true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 2, 0, 99.0)) {
        ml_print_test_summary("top_matrix upper-triangular mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_is_upper_triangular(&mat)) {
        ml_print_test_summary("top_matrix upper-triangular false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 46: is_lower_triangular
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix lower-triangular create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0) ||
        !top_matrix_set(&mat, 1, 2, 0.0) ||
        !top_matrix_set(&mat, 2, 0, 3.0) ||
        !top_matrix_set(&mat, 2, 1, 5.0) ||
        !top_matrix_set(&mat, 2, 2, 6.0)) {
        ml_print_test_summary("top_matrix lower-triangular setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_is_lower_triangular(&mat)) {
        ml_print_test_summary("top_matrix lower-triangular true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 2, 99.0)) {
        ml_print_test_summary("top_matrix lower-triangular mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_is_lower_triangular(&mat)) {
        ml_print_test_summary("top_matrix lower-triangular false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_is_upper_triangular(&mat)) {
        ml_print_test_summary("top_matrix upper-triangular empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_is_lower_triangular(&mat)) {
        ml_print_test_summary("top_matrix lower-triangular empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 47: zero_upper_inplace
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix zero-upper create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0) ||
        !top_matrix_set(&mat, 2, 0, 7.0) ||
        !top_matrix_set(&mat, 2, 1, 8.0) ||
        !top_matrix_set(&mat, 2, 2, 9.0)) {
        ml_print_test_summary("top_matrix zero-upper setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero_upper_inplace(&mat)) {
        ml_print_test_summary("top_matrix zero-upper", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 4.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 5.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 2, 0, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 2, 1, &value) || value != 8.0 ||
        !top_matrix_get(&mat, 2, 2, &value) || value != 9.0) {
        ml_print_test_summary("top_matrix zero-upper verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 48: zero_lower_inplace
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix zero-lower create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0) ||
        !top_matrix_set(&mat, 2, 0, 7.0) ||
        !top_matrix_set(&mat, 2, 1, 8.0) ||
        !top_matrix_set(&mat, 2, 2, 9.0)) {
        ml_print_test_summary("top_matrix zero-lower setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero_lower_inplace(&mat)) {
        ml_print_test_summary("top_matrix zero-lower", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 3.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 5.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 6.0 ||
        !top_matrix_get(&mat, 2, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 2, 1, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 2, 2, &value) || value != 9.0) {
        ml_print_test_summary("top_matrix zero-lower verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 49: get_diagonal
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix get-diagonal create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix get-diagonal setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_vector_set_empty(&vec_out);

    if (!top_matrix_get_diagonal(&vec_out, &mat)) {
        ml_print_test_summary("top_matrix get-diagonal", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (vec_out.length != 2) {
        ml_print_test_summary("top_matrix get-diagonal length", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec_out, 0, &value) || value != 1.0 ||
        !top_vector_get(&vec_out, 1, &value) || value != 5.0) {
        ml_print_test_summary("top_matrix get-diagonal verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec_out);

    /* Cross-type shared ownership must be rejected before destination
     * destruction can free the matrix's allocation. */
    vec_out.length = mat.rows * mat.cols;
    vec_out.data = mat.data;
    original_data = mat.data;
    if (top_matrix_get_diagonal(&vec_out, &mat) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix get-diagonal shared-owner rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&vec_out);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec_out);

    vec_out.length = 1u;
    vec_out.data = NULL;
    if (top_matrix_get_diagonal(&vec_out, &mat) ||
        vec_out.length != 1u || vec_out.data != NULL ||
        !top_matrix_is_valid(&mat) || mat.data != original_data) {
        ml_print_test_summary("top_matrix get-diagonal invalid-dst rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&vec_out);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec_out);
    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    top_vector_set_empty(&vec_out);

    if (!top_matrix_get_diagonal(&vec_out, &mat)) {
        ml_print_test_summary("top_matrix get-diagonal empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (vec_out.length != 0) {
        ml_print_test_summary("top_matrix get-diagonal empty length", ML_STATUS_ERROR);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec_out);

        /*
     * Test 50: all_finite
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix all-finite create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0)) {
        ml_print_test_summary("top_matrix all-finite setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_all_finite(&mat)) {
        ml_print_test_summary("top_matrix all-finite true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    mat.data[1] = NAN;
    if (top_matrix_all_finite(&mat)) {
        ml_print_test_summary("top_matrix all-finite false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_all_finite(&mat)) {
        ml_print_test_summary("top_matrix all-finite empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 51: sum_squares
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix sum-squares create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0)) {
        ml_print_test_summary("top_matrix sum-squares setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_sum_squares(&mat, &value) || value != 30.0) {
        ml_print_test_summary("top_matrix sum-squares", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_sum_squares(&mat, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 2.0 ||
        mat.data[2] != 3.0 || mat.data[3] != 4.0) {
        ml_print_test_summary("top_matrix sum-squares data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_sum_squares(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix sum-squares object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_sum_squares(&mat, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix sum-squares empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 52: frobenius_norm
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix frobenius create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 3.0) ||
        !top_matrix_set(&mat, 0, 1, 4.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix frobenius setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_frobenius_norm(&mat, &value) || fabs(value - 5.0) > 1e-12) {
        ml_print_test_summary("top_matrix frobenius", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_frobenius_norm(&mat, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 3.0 || mat.data[1] != 4.0) {
        ml_print_test_summary("top_matrix frobenius data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_frobenius_norm(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix frobenius object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1e200) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        !top_matrix_frobenius_norm(&mat, &value) || value != 1e200) {
        ml_print_test_summary("top_matrix frobenius avoids square overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_frobenius_norm(&mat, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix frobenius empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 53: outer_product
     */
    if (!top_vector_create(&vec_in, 3)) {
        ml_print_test_summary("top_matrix outer-product vec_in create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&vec_out, 2)) {
        ml_print_test_summary("top_matrix outer-product vec_out create", ML_STATUS_ERROR);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec_in, 0, 1.0) ||
        !top_vector_set(&vec_in, 1, 2.0) ||
        !top_vector_set(&vec_in, 2, 3.0) ||
        !top_vector_set(&vec_out, 0, 4.0) ||
        !top_vector_set(&vec_out, 1, 5.0)) {
        ml_print_test_summary("top_matrix outer-product setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&product);

    if (!top_matrix_outer_product(&product, &vec_in, &vec_out)) {
        ml_print_test_summary("top_matrix outer-product", ML_STATUS_ERROR);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }

    if (product.rows != 3 || product.cols != 2) {
        ml_print_test_summary("top_matrix outer-product shape", ML_STATUS_ERROR);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        top_matrix_destroy(&product);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&product, 0, 0, &value) || value != 4.0 ||
        !top_matrix_get(&product, 0, 1, &value) || value != 5.0 ||
        !top_matrix_get(&product, 1, 0, &value) || value != 8.0 ||
        !top_matrix_get(&product, 1, 1, &value) || value != 10.0 ||
        !top_matrix_get(&product, 2, 0, &value) || value != 12.0 ||
        !top_matrix_get(&product, 2, 1, &value) || value != 15.0) {
        ml_print_test_summary("top_matrix outer-product verification", ML_STATUS_ERROR);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        top_matrix_destroy(&product);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&product);

    product.rows = 1u;
    product.cols = vec_in.length;
    product.data = vec_in.data;
    original_data = vec_in.data;
    if (top_matrix_outer_product(&product, &vec_in, &vec_out) ||
        !top_vector_is_valid(&vec_in) || vec_in.data != original_data ||
        vec_in.data[0] != 1.0 || vec_in.data[2] != 3.0) {
        ml_print_test_summary("top_matrix outer-product lhs shared-owner rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&product);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }
    top_matrix_set_empty(&product);

    product.rows = 1u;
    product.cols = vec_out.length;
    product.data = vec_out.data;
    original_data = vec_out.data;
    if (top_matrix_outer_product(&product, &vec_in, &vec_out) ||
        !top_vector_is_valid(&vec_out) || vec_out.data != original_data ||
        vec_out.data[0] != 4.0 || vec_out.data[1] != 5.0) {
        ml_print_test_summary("top_matrix outer-product rhs shared-owner rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&product);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }
    top_matrix_set_empty(&product);

    product.rows = 1u;
    product.cols = 1u;
    product.data = NULL;
    if (top_matrix_outer_product(&product, &vec_in, &vec_out) ||
        product.rows != 1u || product.cols != 1u || product.data != NULL ||
        !top_vector_is_valid(&vec_in) || !top_vector_is_valid(&vec_out)) {
        ml_print_test_summary("top_matrix outer-product invalid-dst rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&product);
        top_vector_destroy(&vec_in);
        top_vector_destroy(&vec_out);
        return ML_STATUS_ERROR;
    }
    top_matrix_set_empty(&product);

    top_vector_destroy(&vec_in);
    top_vector_destroy(&vec_out);

    /*
     * Test 54: transpose_inplace_square
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix transpose-inplace create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0) ||
        !top_matrix_set(&mat, 2, 0, 7.0) ||
        !top_matrix_set(&mat, 2, 1, 8.0) ||
        !top_matrix_set(&mat, 2, 2, 9.0)) {
        ml_print_test_summary("top_matrix transpose-inplace setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_transpose_inplace_square(&mat)) {
        ml_print_test_summary("top_matrix transpose-inplace", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 4.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 7.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 5.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 8.0 ||
        !top_matrix_get(&mat, 2, 0, &value) || value != 3.0 ||
        !top_matrix_get(&mat, 2, 1, &value) || value != 6.0 ||
        !top_matrix_get(&mat, 2, 2, &value) || value != 9.0) {
        ml_print_test_summary("top_matrix transpose-inplace verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix transpose-inplace nonsquare create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_transpose_inplace_square(&mat)) {
        ml_print_test_summary("top_matrix transpose-inplace nonsquare rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 55: add_scalar_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix add-scalar create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0)) {
        ml_print_test_summary("top_matrix add-scalar setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_add_scalar_inplace(&mat, 10.0)) {
        ml_print_test_summary("top_matrix add-scalar", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 11.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 12.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 13.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 14.0) {
        ml_print_test_summary("top_matrix add-scalar verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 56: sub_scalar_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix sub-scalar create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 11.0) ||
        !top_matrix_set(&mat, 0, 1, 12.0) ||
        !top_matrix_set(&mat, 1, 0, 13.0) ||
        !top_matrix_set(&mat, 1, 1, 14.0)) {
        ml_print_test_summary("top_matrix sub-scalar setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_sub_scalar_inplace(&mat, 10.0)) {
        ml_print_test_summary("top_matrix sub-scalar", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 3.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 4.0) {
        ml_print_test_summary("top_matrix sub-scalar verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 57: clip_min_inplace
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix clip-min create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -5.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 2, 3.0)) {
        ml_print_test_summary("top_matrix clip-min setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_clip_min_inplace(&mat, 0.0)) {
        ml_print_test_summary("top_matrix clip-min", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 3.0) {
        ml_print_test_summary("top_matrix clip-min verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 58: clip_max_inplace
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix clip-max create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -5.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 2, 3.0)) {
        ml_print_test_summary("top_matrix clip-max setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_clip_max_inplace(&mat, 1.0)) {
        ml_print_test_summary("top_matrix clip-max", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != -5.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != -1.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_matrix clip-max verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 59: clip_inplace
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix clip create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -5.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 2, 3.0)) {
        ml_print_test_summary("top_matrix clip setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_clip_inplace(&mat, 0.0, 1.5)) {
        ml_print_test_summary("top_matrix clip", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 0.5 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 1.5 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 1.5) {
        ml_print_test_summary("top_matrix clip verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_clip_inplace(&mat, 2.0, 1.0)) {
        ml_print_test_summary("top_matrix clip invalid-range rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_clip_inplace(&mat, NAN, 1.0) ||
        top_matrix_clip_inplace(&mat, 0.0, NAN) ||
        mat.data[0] != 0.0 || mat.data[1] != 0.0 || mat.data[2] != 0.5 ||
        mat.data[3] != 1.0 || mat.data[4] != 1.5 || mat.data[5] != 1.5) {
        ml_print_test_summary("top_matrix clip NaN-range rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 60: row_l2_norm
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix row-l2 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 3.0) ||
        !top_matrix_set(&mat, 0, 1, 4.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 2, 2.0)) {
        ml_print_test_summary("top_matrix row-l2 setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_l2_norm(&mat, 0, &value) || fabs(value - 5.0) > 1e-12) {
        ml_print_test_summary("top_matrix row-l2 row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_l2_norm(&mat, 1, &value) || fabs(value - 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix row-l2 row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_l2_norm(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix row-l2 bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_l2_norm(&mat, 0, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 3.0 || mat.data[1] != 4.0 || mat.data[2] != 0.0) {
        ml_print_test_summary("top_matrix row-l2 data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_l2_norm(&mat, 0, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-l2 object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1e200) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_row_l2_norm(&mat, 0, &value) || value != 1e200) {
        ml_print_test_summary("top_matrix row-l2 avoids square overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 61: col_l2_norm
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix col-l2 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 3.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 2, 12.0)) {
        ml_print_test_summary("top_matrix col-l2 setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_l2_norm(&mat, 0, &value) || fabs(value - 5.0) > 1e-12) {
        ml_print_test_summary("top_matrix col-l2 col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_l2_norm(&mat, 2, &value) || fabs(value - 12.0) > 1e-12) {
        ml_print_test_summary("top_matrix col-l2 col 2", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_l2_norm(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix col-l2 bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_l2_norm(&mat, 0, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 3.0 || mat.data[3] != 4.0) {
        ml_print_test_summary("top_matrix col-l2 data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_l2_norm(&mat, 0, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-l2 object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1e200) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_col_l2_norm(&mat, 0, &value) || value != 1e200) {
        ml_print_test_summary("top_matrix col-l2 avoids square overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 62: normalize_rows_sum_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix normalize-rows create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 6.0)) {
        ml_print_test_summary("top_matrix normalize-rows setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_normalize_rows_sum_inplace(&mat)) {
        ml_print_test_summary("top_matrix normalize-rows", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 0.5) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.5) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value - 0.25) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value - 0.75) > 1e-12) {
        ml_print_test_summary("top_matrix normalize-rows verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 1, 3)) {
        ml_print_test_summary("top_matrix normalize-rows large create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, -1e308) ||
        !top_matrix_normalize_rows_sum_inplace(&mat) ||
        !isfinite(mat.data[0]) || !isfinite(mat.data[1]) ||
        !isfinite(mat.data[2]) ||
        fabs(mat.data[0] - 1e308) / 1e308 > 1e-12 ||
        mat.data[1] != 1.0 ||
        fabs(mat.data[2] + 1e308) / 1e308 > 1e-12) {
        ml_print_test_summary("top_matrix normalize-rows preserves cancellation residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 0.25) ||
        !top_matrix_set(&mat, 0, 2, -1e308) ||
        top_matrix_normalize_rows_sum_inplace(&mat) ||
        mat.data[0] != 1e308 || mat.data[1] != 0.25 ||
        mat.data[2] != -1e308) {
        ml_print_test_summary("top_matrix normalize-rows nonfinite-output rejection is atomic", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix normalize-rows zero-sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -1.0)) {
        ml_print_test_summary("top_matrix normalize-rows zero-sum setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_normalize_rows_sum_inplace(&mat) ||
        mat.data[0] != 2.0 || mat.data[1] != 2.0 ||
        mat.data[2] != 1.0 || mat.data[3] != -1.0) {
        ml_print_test_summary("top_matrix normalize-rows zero-sum rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 63: normalize_cols_sum_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix normalize-cols create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 3.0) ||
        !top_matrix_set(&mat, 1, 1, 6.0)) {
        ml_print_test_summary("top_matrix normalize-cols setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_normalize_cols_sum_inplace(&mat)) {
        ml_print_test_summary("top_matrix normalize-cols", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 0.25) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value - 0.75) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.25) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value - 0.75) > 1e-12) {
        ml_print_test_summary("top_matrix normalize-cols verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 1)) {
        ml_print_test_summary("top_matrix normalize-cols large create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 2, 0, -1e308) ||
        !top_matrix_normalize_cols_sum_inplace(&mat) ||
        !isfinite(mat.data[0]) || !isfinite(mat.data[1]) ||
        !isfinite(mat.data[2]) ||
        fabs(mat.data[0] - 1e308) / 1e308 > 1e-12 ||
        mat.data[1] != 1.0 ||
        fabs(mat.data[2] + 1e308) / 1e308 > 1e-12) {
        ml_print_test_summary("top_matrix normalize-cols preserves cancellation residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 0, 0.25) ||
        !top_matrix_set(&mat, 2, 0, -1e308) ||
        top_matrix_normalize_cols_sum_inplace(&mat) ||
        mat.data[0] != 1e308 || mat.data[1] != 0.25 ||
        mat.data[2] != -1e308) {
        ml_print_test_summary("top_matrix normalize-cols nonfinite-output rejection is atomic", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix normalize-cols zero-sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -1.0)) {
        ml_print_test_summary("top_matrix normalize-cols zero-sum setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_normalize_cols_sum_inplace(&mat) ||
        mat.data[0] != 2.0 || mat.data[1] != 1.0 ||
        mat.data[2] != 2.0 || mat.data[3] != -1.0) {
        ml_print_test_summary("top_matrix normalize-cols zero-sum rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 64: normalize_frobenius_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix normalize-frobenius create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 3.0) ||
        !top_matrix_set(&mat, 0, 1, 4.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix normalize-frobenius setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_normalize_frobenius_inplace(&mat)) {
        ml_print_test_summary("top_matrix normalize-frobenius", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 0.6) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.8) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value - 0.0) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_matrix normalize-frobenius verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_frobenius_norm(&mat, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix normalize-frobenius final norm", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_normalize_frobenius_inplace(&mat) ||
        !isfinite(mat.data[0]) || !isfinite(mat.data[1]) ||
        !isfinite(mat.data[2]) || !isfinite(mat.data[3]) ||
        mat.data[0] != 0.5 || mat.data[1] != 0.5 ||
        mat.data[2] != 0.5 || mat.data[3] != 0.5) {
        ml_print_test_summary("top_matrix normalize-frobenius avoids norm overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix normalize-frobenius zero create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix normalize-frobenius zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_normalize_frobenius_inplace(&mat)) {
        ml_print_test_summary("top_matrix normalize-frobenius zero rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 65: max_abs
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix max-abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, -7.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, -3.0) ||
        !top_matrix_set(&mat, 1, 2, 5.0)) {
        ml_print_test_summary("top_matrix max-abs setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_max_abs(&mat, &value) || value != 7.0) {
        ml_print_test_summary("top_matrix max-abs", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_max_abs(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -1.0 || mat.data[1] != 2.0 || mat.data[2] != -7.0 ||
        mat.data[3] != 4.0 || mat.data[4] != -3.0 || mat.data[5] != 5.0) {
        ml_print_test_summary("top_matrix max-abs data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_max_abs(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix max-abs object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (top_matrix_max_abs(&mat, &value)) {
        ml_print_test_summary("top_matrix max-abs empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 66: row_max_abs
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix row-max-abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, -7.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, -3.0) ||
        !top_matrix_set(&mat, 1, 2, 5.0)) {
        ml_print_test_summary("top_matrix row-max-abs setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_max_abs(&mat, 0, &value) || value != 7.0) {
        ml_print_test_summary("top_matrix row-max-abs row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_max_abs(&mat, 1, &value) || value != 5.0) {
        ml_print_test_summary("top_matrix row-max-abs row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_max_abs(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix row-max-abs bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_max_abs(&mat, 0, &mat.data[5]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -1.0 || mat.data[1] != 2.0 || mat.data[2] != -7.0 ||
        mat.data[3] != 4.0 || mat.data[4] != -3.0 || mat.data[5] != 5.0) {
        ml_print_test_summary("top_matrix row-max-abs data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_max_abs(&mat, 0, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-max-abs object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 67: col_max_abs
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix col-max-abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, -7.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, -3.0) ||
        !top_matrix_set(&mat, 1, 2, 5.0)) {
        ml_print_test_summary("top_matrix col-max-abs setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_max_abs(&mat, 0, &value) || value != 4.0) {
        ml_print_test_summary("top_matrix col-max-abs col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_max_abs(&mat, 2, &value) || value != 7.0) {
        ml_print_test_summary("top_matrix col-max-abs col 2", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_max_abs(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix col-max-abs bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_max_abs(&mat, 2, &mat.data[0]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -1.0 || mat.data[1] != 2.0 || mat.data[2] != -7.0 ||
        mat.data[3] != 4.0 || mat.data[4] != -3.0 || mat.data[5] != 5.0) {
        ml_print_test_summary("top_matrix col-max-abs data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_max_abs(&mat, 2, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-max-abs object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 68: argmax
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix argmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 9.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 9.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix argmax setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_argmax(&mat, &row_index, &col_index) ||
        row_index != 0 || col_index != 1) {
        ml_print_test_summary("top_matrix argmax first-maximum rule", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    col_index = 77u;
    if (top_matrix_argmax(&mat, (size_t*)&mat.data[1], &col_index) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 9.0 || mat.data[3] != 9.0 ||
        col_index != 77u) {
        ml_print_test_summary("top_matrix argmax row-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    row_index = 77u;
    if (top_matrix_argmax(&mat, &row_index, (size_t*)&mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 9.0 || mat.data[3] != 9.0 ||
        row_index != 77u) {
        ml_print_test_summary("top_matrix argmax col-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    col_index = 77u;
    if (top_matrix_argmax(&mat, (size_t*)&mat, &col_index) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data || col_index != 77u) {
        ml_print_test_summary("top_matrix argmax row-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    row_index = 77u;
    if (top_matrix_argmax(&mat, &row_index, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data || row_index != 77u) {
        ml_print_test_summary("top_matrix argmax col-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    row_index = 77u;
    if (top_matrix_argmax(&mat, &row_index, &row_index) || row_index != 77u ||
        !top_matrix_is_valid(&mat) || mat.data != original_data) {
        ml_print_test_summary("top_matrix argmax overlapping-outputs rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (top_matrix_argmax(&mat, &row_index, &col_index)) {
        ml_print_test_summary("top_matrix argmax empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 69: argmin
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix argmin create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -7.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, -7.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix argmin setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_argmin(&mat, &row_index, &col_index) ||
        row_index != 0 || col_index != 0) {
        ml_print_test_summary("top_matrix argmin first-minimum rule", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    col_index = 77u;
    if (top_matrix_argmin(&mat, (size_t*)&mat.data[1], &col_index) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -7.0 || mat.data[1] != 2.0 || mat.data[3] != -7.0 ||
        col_index != 77u) {
        ml_print_test_summary("top_matrix argmin row-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    row_index = 77u;
    if (top_matrix_argmin(&mat, &row_index, (size_t*)&mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -7.0 || mat.data[1] != 2.0 || mat.data[3] != -7.0 ||
        row_index != 77u) {
        ml_print_test_summary("top_matrix argmin col-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    col_index = 77u;
    if (top_matrix_argmin(&mat, (size_t*)&mat, &col_index) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data || col_index != 77u) {
        ml_print_test_summary("top_matrix argmin row-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    row_index = 77u;
    if (top_matrix_argmin(&mat, &row_index, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data || row_index != 77u) {
        ml_print_test_summary("top_matrix argmin col-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    row_index = 77u;
    if (top_matrix_argmin(&mat, &row_index, &row_index) || row_index != 77u ||
        !top_matrix_is_valid(&mat) || mat.data != original_data) {
        ml_print_test_summary("top_matrix argmin overlapping-outputs rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (top_matrix_argmin(&mat, &row_index, &col_index)) {
        ml_print_test_summary("top_matrix argmin empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

        /*
     * Test 70: sum_abs
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix sum-abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, -3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0)) {
        ml_print_test_summary("top_matrix sum-abs setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_sum_abs(&mat, &value) || value != 10.0) {
        ml_print_test_summary("top_matrix sum-abs", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_sum_abs(&mat, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -1.0 || mat.data[1] != 2.0 ||
        mat.data[2] != -3.0 || mat.data[3] != 4.0) {
        ml_print_test_summary("top_matrix sum-abs data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_sum_abs(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix sum-abs object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_sum_abs(&mat, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix sum-abs empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 71: mean_abs
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix mean-abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, -3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0)) {
        ml_print_test_summary("top_matrix mean-abs setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_abs(&mat, &value) || fabs(value - 2.5) > 1e-12) {
        ml_print_test_summary("top_matrix mean-abs", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_mean_abs(&mat, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -1.0 || mat.data[1] != 2.0 ||
        mat.data[2] != -3.0 || mat.data[3] != 4.0) {
        ml_print_test_summary("top_matrix mean-abs data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_abs(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix mean-abs object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_mean_abs(&mat, &value) ||
        !isfinite(value) || value != 1e308) {
        ml_print_test_summary("top_matrix mean-abs large-value stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (top_matrix_mean_abs(&mat, &value)) {
        ml_print_test_summary("top_matrix mean-abs empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 72: max_abs_diff
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix max-abs-diff src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix max-abs-diff dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 2.0) ||
        !top_matrix_set(&src, 1, 0, 3.0) ||
        !top_matrix_set(&src, 1, 1, 4.0) ||
        !top_matrix_set(&dst, 0, 0, 1.5) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 1, 0, 2.0) ||
        !top_matrix_set(&dst, 1, 1, 8.0)) {
        ml_print_test_summary("top_matrix max-abs-diff setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_max_abs_diff(&src, &dst, &value) || value != 4.0) {
        ml_print_test_summary("top_matrix max-abs-diff", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_max_abs_diff(&src, &dst, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 ||
        src.data[2] != 3.0 || src.data[3] != 4.0) {
        ml_print_test_summary("top_matrix max-abs-diff first-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_max_abs_diff(&src, &dst, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix max-abs-diff first-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_max_abs_diff(&src, &dst, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 1.5 || dst.data[1] != 1.0 ||
        dst.data[2] != 2.0 || dst.data[3] != 8.0) {
        ml_print_test_summary("top_matrix max-abs-diff second-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_max_abs_diff(&src, &dst, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix max-abs-diff second-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix max-abs-diff mismatch src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 3)) {
        ml_print_test_summary("top_matrix max-abs-diff mismatch dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_max_abs_diff(&src, &dst, &value)) {
        ml_print_test_summary("top_matrix max-abs-diff mismatch rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 73: equal_tol
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix equal-tol src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix equal-tol dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 2.0) ||
        !top_matrix_set(&src, 1, 0, 3.0) ||
        !top_matrix_set(&src, 1, 1, 4.0) ||
        !top_matrix_set(&dst, 0, 0, 1.0005) ||
        !top_matrix_set(&dst, 0, 1, 1.9995) ||
        !top_matrix_set(&dst, 1, 0, 3.0001) ||
        !top_matrix_set(&dst, 1, 1, 4.0004)) {
        ml_print_test_summary("top_matrix equal-tol setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_equal_tol(&src, &dst, 0.001)) {
        ml_print_test_summary("top_matrix equal-tol true case", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_equal_tol(&src, &dst, 0.00001)) {
        ml_print_test_summary("top_matrix equal-tol false case", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_equal_tol(&src, &dst, -1.0)) {
        ml_print_test_summary("top_matrix equal-tol negative tol rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 74: rmse
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix rmse src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix rmse dst create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 2.0) ||
        !top_matrix_set(&src, 1, 0, 3.0) ||
        !top_matrix_set(&src, 1, 1, 4.0) ||
        !top_matrix_set(&dst, 0, 0, 2.0) ||
        !top_matrix_set(&dst, 0, 1, 2.0) ||
        !top_matrix_set(&dst, 1, 0, 3.0) ||
        !top_matrix_set(&dst, 1, 1, 8.0)) {
        ml_print_test_summary("top_matrix rmse setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_rmse(&src, &dst, &value) || fabs(value - sqrt(4.25)) > 1e-12) {
        ml_print_test_summary("top_matrix rmse", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_rmse(&src, &dst, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 ||
        src.data[2] != 3.0 || src.data[3] != 4.0) {
        ml_print_test_summary("top_matrix rmse first-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_rmse(&src, &dst, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix rmse first-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_rmse(&src, &dst, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 2.0 || dst.data[1] != 2.0 ||
        dst.data[2] != 3.0 || dst.data[3] != 8.0) {
        ml_print_test_summary("top_matrix rmse second-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_rmse(&src, &dst, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix rmse second-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&src) || !top_matrix_zero(&dst) ||
        !top_matrix_set(&src, 0, 0, 1e308) ||
        !top_matrix_rmse(&src, &dst, &value) || value != 5e307) {
        ml_print_test_summary("top_matrix rmse avoids square overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    top_matrix_set_empty(&src);
    top_matrix_set_empty(&dst);
    if (!top_matrix_rmse(&src, &dst, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix rmse empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

        /*
     * Test 75: count_nan
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix count-nan create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix count-nan setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    mat.data[1] = NAN;
    mat.data[5] = NAN;

    if (!top_matrix_count_nan(&mat, &count_value) || count_value != 2) {
        ml_print_test_summary("top_matrix count-nan", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_count_nan(&mat, (size_t*)&mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || !isnan(mat.data[1]) || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || mat.data[4] != 5.0 || !isnan(mat.data[5])) {
        ml_print_test_summary("top_matrix count-nan data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_count_nan(&mat, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix count-nan object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_count_nan(&mat, &count_value) || count_value != 0) {
        ml_print_test_summary("top_matrix count-nan empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 76: count_inf
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix count-inf create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix count-inf setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    mat.data[0] = INFINITY;
    mat.data[4] = -INFINITY;

    if (!top_matrix_count_inf(&mat, &count_value) || count_value != 2) {
        ml_print_test_summary("top_matrix count-inf", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_count_inf(&mat, (size_t*)&mat.data[3]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        !isinf(mat.data[0]) || mat.data[1] != 2.0 || mat.data[2] != 3.0 ||
        mat.data[3] != 4.0 || !isinf(mat.data[4]) || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix count-inf data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_count_inf(&mat, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix count-inf object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_count_inf(&mat, &count_value) || count_value != 0) {
        ml_print_test_summary("top_matrix count-inf empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 77: count_nonfinite
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix count-nonfinite create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix count-nonfinite setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    mat.data[0] = NAN;
    mat.data[2] = INFINITY;
    mat.data[4] = -INFINITY;

    if (!top_matrix_count_nonfinite(&mat, &count_value) || count_value != 3) {
        ml_print_test_summary("top_matrix count-nonfinite", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_count_nonfinite(&mat, (size_t*)&mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        isnan(mat.data[0]) == 0 || mat.data[1] != 2.0 ||
        isinf(mat.data[2]) == 0 || mat.data[3] != 4.0 ||
        isinf(mat.data[4]) == 0 || mat.data[5] != 6.0) {
        ml_print_test_summary("top_matrix count-nonfinite data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_count_nonfinite(&mat, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix count-nonfinite object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_count_nonfinite(&mat, &count_value) || count_value != 0) {
        ml_print_test_summary("top_matrix count-nonfinite empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 78: replace_nan_inplace
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix replace-nan create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix replace-nan setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    mat.data[1] = NAN;
    mat.data[4] = NAN;

    if (!top_matrix_replace_nan_inplace(&mat, -7.0)) {
        ml_print_test_summary("top_matrix replace-nan", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != -7.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 3.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 4.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != -7.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 6.0) {
        ml_print_test_summary("top_matrix replace-nan verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_replace_nan_inplace(&mat, NAN)) {
        ml_print_test_summary("top_matrix replace-nan nonfinite replacement rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 79: replace_nonfinite_inplace
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix replace-nonfinite create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 6.0)) {
        ml_print_test_summary("top_matrix replace-nonfinite setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    mat.data[0] = NAN;
    mat.data[2] = INFINITY;
    mat.data[5] = -INFINITY;

    if (!top_matrix_replace_nonfinite_inplace(&mat, 0.0)) {
        ml_print_test_summary("top_matrix replace-nonfinite", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 0.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 4.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 5.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix replace-nonfinite verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_all_finite(&mat)) {
        ml_print_test_summary("top_matrix replace-nonfinite all-finite check", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_replace_nonfinite_inplace(&mat, INFINITY)) {
        ml_print_test_summary("top_matrix replace-nonfinite nonfinite replacement rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 80: negate_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix negate create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_set(&mat, 1, 0, 3.0) ||
        !top_matrix_set(&mat, 1, 1, -4.0)) {
        ml_print_test_summary("top_matrix negate setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_negate_inplace(&mat)) {
        ml_print_test_summary("top_matrix negate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != -1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != -3.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 4.0) {
        ml_print_test_summary("top_matrix negate verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 81: abs_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, -3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0)) {
        ml_print_test_summary("top_matrix abs setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_abs_inplace(&mat)) {
        ml_print_test_summary("top_matrix abs", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 3.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 4.0) {
        ml_print_test_summary("top_matrix abs verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 82: square_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix square create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, -3.0) ||
        !top_matrix_set(&mat, 1, 1, 4.0)) {
        ml_print_test_summary("top_matrix square setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_square_inplace(&mat)) {
        ml_print_test_summary("top_matrix square", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 4.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 9.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 16.0) {
        ml_print_test_summary("top_matrix square verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 83: sqrt_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix sqrt create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 4.0) ||
        !top_matrix_set(&mat, 1, 0, 9.0) ||
        !top_matrix_set(&mat, 1, 1, 16.0)) {
        ml_print_test_summary("top_matrix sqrt setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_sqrt_inplace(&mat)) {
        ml_print_test_summary("top_matrix sqrt", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 3.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 4.0) {
        ml_print_test_summary("top_matrix sqrt verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 1, 2)) {
        ml_print_test_summary("top_matrix sqrt negative create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -4.0)) {
        ml_print_test_summary("top_matrix sqrt negative setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_sqrt_inplace(&mat)) {
        ml_print_test_summary("top_matrix sqrt negative rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 84: reciprocal_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix reciprocal create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, -8.0)) {
        ml_print_test_summary("top_matrix reciprocal setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_reciprocal_inplace(&mat)) {
        ml_print_test_summary("top_matrix reciprocal", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 1.0) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.5) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value - 0.25) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value + 0.125) > 1e-12) {
        ml_print_test_summary("top_matrix reciprocal verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 1, 2)) {
        ml_print_test_summary("top_matrix reciprocal zero create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0)) {
        ml_print_test_summary("top_matrix reciprocal zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_reciprocal_inplace(&mat)) {
        ml_print_test_summary("top_matrix reciprocal zero rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 85: exp_inplace
     */
    if (!top_matrix_create(&mat, 1, 3)) {
        ml_print_test_summary("top_matrix exp create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 2.0)) {
        ml_print_test_summary("top_matrix exp setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_exp_inplace(&mat)) {
        ml_print_test_summary("top_matrix exp", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 1.0) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - exp(1.0)) > 1e-12 ||
        !top_matrix_get(&mat, 0, 2, &value) || fabs(value - exp(2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix exp verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 86: log_inplace
     */
    if (!top_matrix_create(&mat, 1, 3)) {
        ml_print_test_summary("top_matrix log create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, exp(1.0)) ||
        !top_matrix_set(&mat, 0, 2, exp(2.0))) {
        ml_print_test_summary("top_matrix log setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_log_inplace(&mat)) {
        ml_print_test_summary("top_matrix log", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 0.0) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 1.0) > 1e-12 ||
        !top_matrix_get(&mat, 0, 2, &value) || fabs(value - 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix log verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 1, 2)) {
        ml_print_test_summary("top_matrix log invalid create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0)) {
        ml_print_test_summary("top_matrix log invalid setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_log_inplace(&mat)) {
        ml_print_test_summary("top_matrix log nonpositive rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 87: sigmoid_inplace
     */
    if (!top_matrix_create(&mat, 1, 3)) {
        ml_print_test_summary("top_matrix sigmoid create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 1.0)) {
        ml_print_test_summary("top_matrix sigmoid setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_sigmoid_inplace(&mat)) {
        ml_print_test_summary("top_matrix sigmoid", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 0.2689414213699951) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.5) > 1e-12 ||
        !top_matrix_get(&mat, 0, 2, &value) || fabs(value - 0.7310585786300049) > 1e-12) {
        ml_print_test_summary("top_matrix sigmoid verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 88: tanh_inplace
     */
    if (!top_matrix_create(&mat, 1, 3)) {
        ml_print_test_summary("top_matrix tanh create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 1.0)) {
        ml_print_test_summary("top_matrix tanh setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_tanh_inplace(&mat)) {
        ml_print_test_summary("top_matrix tanh", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - tanh(-1.0)) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.0) > 1e-12 ||
        !top_matrix_get(&mat, 0, 2, &value) || fabs(value - tanh(1.0)) > 1e-12) {
        ml_print_test_summary("top_matrix tanh verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 89: relu_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix relu create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, -3.0)) {
        ml_print_test_summary("top_matrix relu setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_relu_inplace(&mat)) {
        ml_print_test_summary("top_matrix relu", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 0.0) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.0) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value - 2.0) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_matrix relu verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 90: add_row_vector_inplace
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix add-row-vector create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix add-row-vector zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&vec_in, 3)) {
        ml_print_test_summary("top_matrix add-row-vector vec create", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec_in, 0, 1.0) ||
        !top_vector_set(&vec_in, 1, 2.0) ||
        !top_vector_set(&vec_in, 2, 3.0)) {
        ml_print_test_summary("top_matrix add-row-vector vec setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_add_row_vector_inplace(&mat, &vec_in)) {
        ml_print_test_summary("top_matrix add-row-vector", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 3.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 1.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 2.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 3.0) {
        ml_print_test_summary("top_matrix add-row-vector verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    top_vector_destroy(&vec_in);

    /*
     * Test 91: add_col_vector_inplace
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix add-col-vector create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_zero(&mat)) {
        ml_print_test_summary("top_matrix add-col-vector zero setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&vec_in, 2)) {
        ml_print_test_summary("top_matrix add-col-vector vec create", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec_in, 0, 10.0) ||
        !top_vector_set(&vec_in, 1, 20.0)) {
        ml_print_test_summary("top_matrix add-col-vector vec setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_add_col_vector_inplace(&mat, &vec_in)) {
        ml_print_test_summary("top_matrix add-col-vector", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || value != 10.0 ||
        !top_matrix_get(&mat, 0, 1, &value) || value != 10.0 ||
        !top_matrix_get(&mat, 0, 2, &value) || value != 10.0 ||
        !top_matrix_get(&mat, 1, 0, &value) || value != 20.0 ||
        !top_matrix_get(&mat, 1, 1, &value) || value != 20.0 ||
        !top_matrix_get(&mat, 1, 2, &value) || value != 20.0) {
        ml_print_test_summary("top_matrix add-col-vector verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        top_vector_destroy(&vec_in);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    top_vector_destroy(&vec_in);

    /*
     * Test 92: row_argmax
     */
    if (!top_matrix_create(&mat, 2, 4)) {
        ml_print_test_summary("top_matrix row-argmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 9.0) ||
        !top_matrix_set(&mat, 0, 2, 9.0) ||
        !top_matrix_set(&mat, 0, 3, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 2, 8.0) ||
        !top_matrix_set(&mat, 1, 3, 1.0)) {
        ml_print_test_summary("top_matrix row-argmax setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_argmax(&mat, 0, &col_index) || col_index != 1) {
        ml_print_test_summary("top_matrix row-argmax row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_argmax(&mat, 1, &col_index) || col_index != 2) {
        ml_print_test_summary("top_matrix row-argmax row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    col_index = 77u;
    if (top_matrix_row_argmax(&mat, 99, &col_index) || col_index != 77u) {
        ml_print_test_summary("top_matrix row-argmax bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_argmax(&mat, 0, (size_t*)&mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 9.0 ||
        mat.data[2] != 9.0 || mat.data[6] != 8.0) {
        ml_print_test_summary("top_matrix row-argmax data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_argmax(&mat, 0, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 4u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-argmax object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 93: row_argmin
     */
    if (!top_matrix_create(&mat, 2, 4)) {
        ml_print_test_summary("top_matrix row-argmin create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -5.0) ||
        !top_matrix_set(&mat, 0, 1, -5.0) ||
        !top_matrix_set(&mat, 0, 2, 9.0) ||
        !top_matrix_set(&mat, 0, 3, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 4.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 2, -8.0) ||
        !top_matrix_set(&mat, 1, 3, 1.0)) {
        ml_print_test_summary("top_matrix row-argmin setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_argmin(&mat, 0, &col_index) || col_index != 0) {
        ml_print_test_summary("top_matrix row-argmin row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_argmin(&mat, 1, &col_index) || col_index != 2) {
        ml_print_test_summary("top_matrix row-argmin row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    col_index = 77u;
    if (top_matrix_row_argmin(&mat, 99, &col_index) || col_index != 77u) {
        ml_print_test_summary("top_matrix row-argmin bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_argmin(&mat, 0, (size_t*)&mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -5.0 || mat.data[1] != -5.0 ||
        mat.data[2] != 9.0 || mat.data[6] != -8.0) {
        ml_print_test_summary("top_matrix row-argmin data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_argmin(&mat, 0, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 4u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-argmin object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 94: row_softmax_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix row-softmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0)) {
        ml_print_test_summary("top_matrix row-softmax setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_softmax_inplace(&mat)) {
        ml_print_test_summary("top_matrix row-softmax", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 0.5) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.5) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value - 0.2689414213699951) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value - 0.7310585786300049) > 1e-12) {
        ml_print_test_summary("top_matrix row-softmax verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_sum(&mat, 0, &value) || fabs(value - 1.0) > 1e-12 ||
        !top_matrix_row_sum(&mat, 1, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix row-softmax row sums", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 95: col_argmax
     */
    if (!top_matrix_create(&mat, 3, 2)) {
        ml_print_test_summary("top_matrix col-argmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 9.0) ||
        !top_matrix_set(&mat, 1, 0, 9.0) ||
        !top_matrix_set(&mat, 1, 1, 9.0) ||
        !top_matrix_set(&mat, 2, 0, 3.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0)) {
        ml_print_test_summary("top_matrix col-argmax setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_argmax(&mat, 0, &row_index) || row_index != 1) {
        ml_print_test_summary("top_matrix col-argmax col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_argmax(&mat, 1, &row_index) || row_index != 0) {
        ml_print_test_summary("top_matrix col-argmax col 1 first-maximum rule", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    row_index = 77u;
    if (top_matrix_col_argmax(&mat, 99, &row_index) || row_index != 77u) {
        ml_print_test_summary("top_matrix col-argmax bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_argmax(&mat, 0, (size_t*)&mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[1] != 9.0 ||
        mat.data[2] != 9.0 || mat.data[4] != 3.0) {
        ml_print_test_summary("top_matrix col-argmax data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_argmax(&mat, 0, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-argmax object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 96: col_argmin
     */
    if (!top_matrix_create(&mat, 3, 2)) {
        ml_print_test_summary("top_matrix col-argmin create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -5.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, -5.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 3.0) ||
        !top_matrix_set(&mat, 2, 1, -8.0)) {
        ml_print_test_summary("top_matrix col-argmin setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_argmin(&mat, 0, &row_index) || row_index != 0) {
        ml_print_test_summary("top_matrix col-argmin col 0 first-minimum rule", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_argmin(&mat, 1, &row_index) || row_index != 2) {
        ml_print_test_summary("top_matrix col-argmin col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    row_index = 77u;
    if (top_matrix_col_argmin(&mat, 99, &row_index) || row_index != 77u) {
        ml_print_test_summary("top_matrix col-argmin bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_argmin(&mat, 0, (size_t*)&mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != -5.0 || mat.data[1] != 2.0 ||
        mat.data[2] != -5.0 || mat.data[5] != -8.0) {
        ml_print_test_summary("top_matrix col-argmin data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_argmin(&mat, 0, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-argmin object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 97: col_softmax_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix col-softmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0)) {
        ml_print_test_summary("top_matrix col-softmax setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_softmax_inplace(&mat)) {
        ml_print_test_summary("top_matrix col-softmax", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value - 0.2689414213699951) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value - 0.7310585786300049) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value - 0.11920292202211755) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value - 0.8807970779778823) > 1e-12) {
        ml_print_test_summary("top_matrix col-softmax verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_sum(&mat, 0, &value) || fabs(value - 1.0) > 1e-12 ||
        !top_matrix_col_sum(&mat, 1, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix col-softmax column sums", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 98: row_log_softmax_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix row-log-softmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0)) {
        ml_print_test_summary("top_matrix row-log-softmax setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_log_softmax_inplace(&mat)) {
        ml_print_test_summary("top_matrix row-log-softmax", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value + 0.6931471805599453) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value + 0.6931471805599453) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value + 1.3132616875182228) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value + 0.31326168751822286) > 1e-12) {
        ml_print_test_summary("top_matrix row-log-softmax verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 99: col_log_softmax_inplace
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix col-log-softmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0)) {
        ml_print_test_summary("top_matrix col-log-softmax setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_log_softmax_inplace(&mat)) {
        ml_print_test_summary("top_matrix col-log-softmax", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&mat, 0, 0, &value) || fabs(value + 1.3132616875182228) > 1e-12 ||
        !top_matrix_get(&mat, 1, 0, &value) || fabs(value + 0.31326168751822286) > 1e-12 ||
        !top_matrix_get(&mat, 0, 1, &value) || fabs(value + 2.1269280110429727) > 1e-12 ||
        !top_matrix_get(&mat, 1, 1, &value) || fabs(value + 0.12692801104297263) > 1e-12) {
        ml_print_test_summary("top_matrix col-log-softmax verification", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);


        /*
     * Test 100: row_sum_exp
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix row-sum-exp create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0)) {
        ml_print_test_summary("top_matrix row-sum-exp setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_sum_exp(&mat, 0, &value) ||
        fabs(value - (exp(0.0) + exp(1.0))) > 1e-12) {
        ml_print_test_summary("top_matrix row-sum-exp row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_sum_exp(&mat, 1, &value) ||
        fabs(value - (exp(2.0) + exp(3.0))) > 1e-12) {
        ml_print_test_summary("top_matrix row-sum-exp row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_sum_exp(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix row-sum-exp bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_sum_exp(&mat, 0, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.0 || mat.data[1] != 1.0 ||
        mat.data[2] != 2.0 || mat.data[3] != 3.0) {
        ml_print_test_summary("top_matrix row-sum-exp data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_sum_exp(&mat, 0, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-sum-exp object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 101: col_sum_exp
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix col-sum-exp create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0)) {
        ml_print_test_summary("top_matrix col-sum-exp setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_sum_exp(&mat, 0, &value) ||
        fabs(value - (exp(0.0) + exp(2.0))) > 1e-12) {
        ml_print_test_summary("top_matrix col-sum-exp col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_sum_exp(&mat, 1, &value) ||
        fabs(value - (exp(1.0) + exp(3.0))) > 1e-12) {
        ml_print_test_summary("top_matrix col-sum-exp col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_sum_exp(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix col-sum-exp bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_sum_exp(&mat, 1, &mat.data[0]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.0 || mat.data[1] != 1.0 ||
        mat.data[2] != 2.0 || mat.data[3] != 3.0) {
        ml_print_test_summary("top_matrix col-sum-exp data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_sum_exp(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-sum-exp object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 102: cross_entropy_mean_one_hot
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix cross-entropy probs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix cross-entropy targets create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.25) ||
        !top_matrix_set(&src, 0, 1, 0.75) ||
        !top_matrix_set(&src, 1, 0, 0.80) ||
        !top_matrix_set(&src, 1, 1, 0.20) ||
        !top_matrix_set(&dst, 0, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix cross-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_cross_entropy_mean_one_hot(&src, &dst, &value) ||
        fabs(value - ((-log(0.75) - log(0.80)) / 2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix cross-entropy", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_cross_entropy_mean_one_hot(&src, &dst, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.25 || src.data[1] != 0.75 ||
        src.data[2] != 0.80 || src.data[3] != 0.20) {
        ml_print_test_summary("top_matrix cross-entropy probs-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_cross_entropy_mean_one_hot(&src, &dst, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix cross-entropy probs-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_cross_entropy_mean_one_hot(&src, &dst, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.0 || dst.data[1] != 1.0 ||
        dst.data[2] != 1.0 || dst.data[3] != 0.0) {
        ml_print_test_summary("top_matrix cross-entropy targets-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_cross_entropy_mean_one_hot(&src, &dst, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix cross-entropy targets-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 103: nll_mean_one_hot
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix nll log-probs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix nll targets create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, log(0.25)) ||
        !top_matrix_set(&src, 0, 1, log(0.75)) ||
        !top_matrix_set(&src, 1, 0, log(0.80)) ||
        !top_matrix_set(&src, 1, 1, log(0.20)) ||
        !top_matrix_set(&dst, 0, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix nll setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_nll_mean_one_hot(&src, &dst, &value) ||
        fabs(value - ((-log(0.75) - log(0.80)) / 2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix nll", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_nll_mean_one_hot(&src, &dst, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != log(0.25) || src.data[1] != log(0.75) ||
        src.data[2] != log(0.80) || src.data[3] != log(0.20)) {
        ml_print_test_summary("top_matrix nll log-probs-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_nll_mean_one_hot(&src, &dst, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix nll log-probs-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_nll_mean_one_hot(&src, &dst, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.0 || dst.data[1] != 1.0 ||
        dst.data[2] != 1.0 || dst.data[3] != 0.0) {
        ml_print_test_summary("top_matrix nll targets-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_nll_mean_one_hot(&src, &dst, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix nll targets-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 104: accuracy_one_hot_argmax
     */
    if (!top_matrix_create(&src, 3, 3)) {
        ml_print_test_summary("top_matrix accuracy scores create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 3, 3)) {
        ml_print_test_summary("top_matrix accuracy targets create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 4.0) ||
        !top_matrix_set(&src, 0, 2, 2.0) ||
        !top_matrix_set(&src, 1, 0, 5.0) ||
        !top_matrix_set(&src, 1, 1, 1.0) ||
        !top_matrix_set(&src, 1, 2, 0.0) ||
        !top_matrix_set(&src, 2, 0, 1.0) ||
        !top_matrix_set(&src, 2, 1, 2.0) ||
        !top_matrix_set(&src, 2, 2, 3.0) ||
        !top_matrix_set(&dst, 0, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 0, 2, 0.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 1, 2, 0.0) ||
        !top_matrix_set(&dst, 2, 0, 0.0) ||
        !top_matrix_set(&dst, 2, 1, 1.0) ||
        !top_matrix_set(&dst, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix accuracy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_accuracy_one_hot_argmax(&src, &dst, &value) ||
        fabs(value - (2.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix accuracy", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_accuracy_one_hot_argmax(&src, &dst, &src.data[4]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[4] != 1.0 || src.data[8] != 3.0) {
        ml_print_test_summary("top_matrix accuracy scores-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_accuracy_one_hot_argmax(&src, &dst, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 3u || src.cols != 3u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix accuracy scores-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_accuracy_one_hot_argmax(&src, &dst, &dst.data[7]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[1] != 1.0 || dst.data[3] != 1.0 || dst.data[7] != 1.0) {
        ml_print_test_summary("top_matrix accuracy targets-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_accuracy_one_hot_argmax(&src, &dst, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 3u || dst.cols != 3u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix accuracy targets-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

        /*
     * Test 105: rows_sum_to_value_tol
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix rows-sum-to-value create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 0.25) ||
        !top_matrix_set(&mat, 1, 1, 0.75)) {
        ml_print_test_summary("top_matrix rows-sum-to-value setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_rows_sum_to_value_tol(&mat, 1.0, 1e-12)) {
        ml_print_test_summary("top_matrix rows-sum-to-value true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_rows_sum_to_value_tol(&mat, 1.0, -1.0)) {
        ml_print_test_summary("top_matrix rows-sum-to-value invalid tol rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 1, 1, 0.70)) {
        ml_print_test_summary("top_matrix rows-sum-to-value mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_rows_sum_to_value_tol(&mat, 1.0, 1e-12)) {
        ml_print_test_summary("top_matrix rows-sum-to-value false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_rows_sum_to_value_tol(&mat, 1.0, 1e-12)) {
        ml_print_test_summary("top_matrix rows-sum-to-value empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 106: cols_sum_to_value_tol
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix cols-sum-to-value create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.25) ||
        !top_matrix_set(&mat, 1, 0, 0.75) ||
        !top_matrix_set(&mat, 0, 1, 0.25) ||
        !top_matrix_set(&mat, 1, 1, 0.75)) {
        ml_print_test_summary("top_matrix cols-sum-to-value setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_cols_sum_to_value_tol(&mat, 1.0, 1e-12)) {
        ml_print_test_summary("top_matrix cols-sum-to-value true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 1, 1, 0.70)) {
        ml_print_test_summary("top_matrix cols-sum-to-value mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_cols_sum_to_value_tol(&mat, 1.0, 1e-12)) {
        ml_print_test_summary("top_matrix cols-sum-to-value false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_cols_sum_to_value_tol(&mat, 1.0, 1e-12)) {
        ml_print_test_summary("top_matrix cols-sum-to-value empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 107: rows_are_probability_distributions
     */
    if (!top_matrix_create(&mat, 2, 3)) {
        ml_print_test_summary("top_matrix rows-probability create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.2) ||
        !top_matrix_set(&mat, 0, 1, 0.3) ||
        !top_matrix_set(&mat, 0, 2, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 0.1) ||
        !top_matrix_set(&mat, 1, 1, 0.2) ||
        !top_matrix_set(&mat, 1, 2, 0.7)) {
        ml_print_test_summary("top_matrix rows-probability setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_rows_are_probability_distributions(&mat, 1e-12)) {
        ml_print_test_summary("top_matrix rows-probability true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 1, 1, -0.2)) {
        ml_print_test_summary("top_matrix rows-probability mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_rows_are_probability_distributions(&mat, 1e-12)) {
        ml_print_test_summary("top_matrix rows-probability false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_rows_are_probability_distributions(&mat, 1e-12)) {
        ml_print_test_summary("top_matrix rows-probability empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 108: cols_are_probability_distributions
     */
    if (!top_matrix_create(&mat, 3, 2)) {
        ml_print_test_summary("top_matrix cols-probability create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.2) ||
        !top_matrix_set(&mat, 1, 0, 0.3) ||
        !top_matrix_set(&mat, 2, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 0.1) ||
        !top_matrix_set(&mat, 1, 1, 0.2) ||
        !top_matrix_set(&mat, 2, 1, 0.7)) {
        ml_print_test_summary("top_matrix cols-probability setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_cols_are_probability_distributions(&mat, 1e-12)) {
        ml_print_test_summary("top_matrix cols-probability true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 2, 1, 0.6)) {
        ml_print_test_summary("top_matrix cols-probability mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_cols_are_probability_distributions(&mat, 1e-12)) {
        ml_print_test_summary("top_matrix cols-probability false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_cols_are_probability_distributions(&mat, 1e-12)) {
        ml_print_test_summary("top_matrix cols-probability empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 109: rows_are_one_hot
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix rows-one-hot create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 0.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 1.0)) {
        ml_print_test_summary("top_matrix rows-one-hot setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_rows_are_one_hot(&mat)) {
        ml_print_test_summary("top_matrix rows-one-hot true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 2, 1, 1.0)) {
        ml_print_test_summary("top_matrix rows-one-hot mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_rows_are_one_hot(&mat)) {
        ml_print_test_summary("top_matrix rows-one-hot false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_rows_are_one_hot(&mat)) {
        ml_print_test_summary("top_matrix rows-one-hot empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

        /*
     * Test 110: cols_are_one_hot
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix cols-one-hot create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 2, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 1.0)) {
        ml_print_test_summary("top_matrix cols-one-hot setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_cols_are_one_hot(&mat)) {
        ml_print_test_summary("top_matrix cols-one-hot true case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 1, 2, 1.0)) {
        ml_print_test_summary("top_matrix cols-one-hot mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_cols_are_one_hot(&mat)) {
        ml_print_test_summary("top_matrix cols-one-hot false case", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    top_matrix_set_empty(&mat);
    if (!top_matrix_cols_are_one_hot(&mat)) {
        ml_print_test_summary("top_matrix cols-one-hot empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 111: row_entropy
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix row-entropy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix row-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_entropy(&mat, 0, 1e-12, &value) ||
        fabs(value - 0.6931471805599453) > 1e-12) {
        ml_print_test_summary("top_matrix row-entropy row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_entropy(&mat, 1, 1e-12, &value) ||
        fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_matrix row-entropy row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_entropy(&mat, 99, 1e-12, &value)) {
        ml_print_test_summary("top_matrix row-entropy bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_entropy(&mat, 0, 1e-12, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 0.5 ||
        mat.data[2] != 1.0 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix row-entropy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_entropy(&mat, 0, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-entropy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 112: col_entropy
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix col-entropy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix col-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_entropy(&mat, 0, 1e-12, &value) ||
        fabs(value - 0.6931471805599453) > 1e-12) {
        ml_print_test_summary("top_matrix col-entropy col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_entropy(&mat, 1, 1e-12, &value) ||
        fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_matrix col-entropy col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_entropy(&mat, 99, 1e-12, &value)) {
        ml_print_test_summary("top_matrix col-entropy bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_entropy(&mat, 0, 1e-12, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 1.0 ||
        mat.data[2] != 0.5 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix col-entropy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_entropy(&mat, 0, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-entropy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 113: mean_row_entropy
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-entropy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix mean-row-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_row_entropy(&mat, 1e-12, &value) ||
        fabs(value - (0.6931471805599453 / 2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix mean-row-entropy", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_mean_row_entropy(&mat, 1e-12, &mat.data[3]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 0.5 ||
        mat.data[2] != 1.0 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-row-entropy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_entropy(&mat, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-entropy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 114: mean_col_entropy
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-entropy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix mean-col-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_col_entropy(&mat, 1e-12, &value) ||
        fabs(value - (0.6931471805599453 / 2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix mean-col-entropy", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_mean_col_entropy(&mat, 1e-12, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 1.0 ||
        mat.data[2] != 0.5 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-col-entropy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_entropy(&mat, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-entropy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 115: row_cross_entropy
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix row-cross-entropy p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix row-cross-entropy q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 0.5) ||
        !top_matrix_set(&src, 1, 0, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 0.25) ||
        !top_matrix_set(&dst, 0, 1, 0.75) ||
        !top_matrix_set(&dst, 1, 0, 0.8) ||
        !top_matrix_set(&dst, 1, 1, 0.2)) {
        ml_print_test_summary("top_matrix row-cross-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_cross_entropy(&src, &dst, 0, 1e-12, &value) ||
        fabs(value - (-0.5 * log(0.25) - 0.5 * log(0.75))) > 1e-12) {
        ml_print_test_summary("top_matrix row-cross-entropy row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_cross_entropy(&src, &dst, 1, 1e-12, &value) ||
        fabs(value - (-log(0.8))) > 1e-12) {
        ml_print_test_summary("top_matrix row-cross-entropy row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_cross_entropy(&src, &dst, 99, 1e-12, &value)) {
        ml_print_test_summary("top_matrix row-cross-entropy bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_row_cross_entropy(&src, &dst, 0, 1e-12, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 0.5 ||
        src.data[2] != 1.0 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix row-cross-entropy p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_cross_entropy(&src, &dst, 0, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix row-cross-entropy p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_row_cross_entropy(&src, &dst, 0, 1e-12, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.25 || dst.data[1] != 0.75 ||
        dst.data[2] != 0.8 || dst.data[3] != 0.2) {
        ml_print_test_summary("top_matrix row-cross-entropy q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_cross_entropy(&src, &dst, 0, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix row-cross-entropy q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 116: col_cross_entropy
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix col-cross-entropy p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix col-cross-entropy q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 1, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 0.25) ||
        !top_matrix_set(&dst, 1, 0, 0.75) ||
        !top_matrix_set(&dst, 0, 1, 0.8) ||
        !top_matrix_set(&dst, 1, 1, 0.2)) {
        ml_print_test_summary("top_matrix col-cross-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_cross_entropy(&src, &dst, 0, 1e-12, &value) ||
        fabs(value - (-0.5 * log(0.25) - 0.5 * log(0.75))) > 1e-12) {
        ml_print_test_summary("top_matrix col-cross-entropy col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_cross_entropy(&src, &dst, 1, 1e-12, &value) ||
        fabs(value - (-log(0.8))) > 1e-12) {
        ml_print_test_summary("top_matrix col-cross-entropy col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_col_cross_entropy(&src, &dst, 0, 1e-12, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 1.0 ||
        src.data[2] != 0.5 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix col-cross-entropy p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_cross_entropy(&src, &dst, 0, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix col-cross-entropy p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_col_cross_entropy(&src, &dst, 0, 1e-12, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.25 || dst.data[1] != 0.8 ||
        dst.data[2] != 0.75 || dst.data[3] != 0.2) {
        ml_print_test_summary("top_matrix col-cross-entropy q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_cross_entropy(&src, &dst, 0, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix col-cross-entropy q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 117: row_kl_divergence
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix row-kl p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix row-kl q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 0.5) ||
        !top_matrix_set(&src, 1, 0, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 0.25) ||
        !top_matrix_set(&dst, 0, 1, 0.75) ||
        !top_matrix_set(&dst, 1, 0, 0.8) ||
        !top_matrix_set(&dst, 1, 1, 0.2)) {
        ml_print_test_summary("top_matrix row-kl setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_kl_divergence(&src, &dst, 0, 1e-12, &value) ||
        fabs(value - (0.5 * log(0.5 / 0.25) + 0.5 * log(0.5 / 0.75))) > 1e-12) {
        ml_print_test_summary("top_matrix row-kl row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_kl_divergence(&src, &dst, 1, 1e-12, &value) ||
        fabs(value - log(1.0 / 0.8)) > 1e-12) {
        ml_print_test_summary("top_matrix row-kl row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_row_kl_divergence(&src, &dst, 0, 1e-12, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 0.5 ||
        src.data[2] != 1.0 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix row-kl p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_kl_divergence(&src, &dst, 0, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix row-kl p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_row_kl_divergence(&src, &dst, 0, 1e-12, &dst.data[1]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.25 || dst.data[1] != 0.75 ||
        dst.data[2] != 0.8 || dst.data[3] != 0.2) {
        ml_print_test_summary("top_matrix row-kl q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_kl_divergence(&src, &dst, 0, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix row-kl q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 118: col_kl_divergence
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix col-kl p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix col-kl q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 1, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 0.25) ||
        !top_matrix_set(&dst, 1, 0, 0.75) ||
        !top_matrix_set(&dst, 0, 1, 0.8) ||
        !top_matrix_set(&dst, 1, 1, 0.2)) {
        ml_print_test_summary("top_matrix col-kl setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_kl_divergence(&src, &dst, 0, 1e-12, &value) ||
        fabs(value - (0.5 * log(0.5 / 0.25) + 0.5 * log(0.5 / 0.75))) > 1e-12) {
        ml_print_test_summary("top_matrix col-kl col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_kl_divergence(&src, &dst, 1, 1e-12, &value) ||
        fabs(value - log(1.0 / 0.8)) > 1e-12) {
        ml_print_test_summary("top_matrix col-kl col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_col_kl_divergence(&src, &dst, 0, 1e-12, &src.data[2]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 1.0 ||
        src.data[2] != 0.5 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix col-kl p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_kl_divergence(&src, &dst, 0, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix col-kl p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_col_kl_divergence(&src, &dst, 0, 1e-12, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.25 || dst.data[1] != 0.8 ||
        dst.data[2] != 0.75 || dst.data[3] != 0.2) {
        ml_print_test_summary("top_matrix col-kl q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_kl_divergence(&src, &dst, 0, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix col-kl q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 119: mean_row_kl_divergence
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-kl p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-kl q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 0.5) ||
        !top_matrix_set(&src, 1, 0, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 0.25) ||
        !top_matrix_set(&dst, 0, 1, 0.75) ||
        !top_matrix_set(&dst, 1, 0, 0.8) ||
        !top_matrix_set(&dst, 1, 1, 0.2)) {
        ml_print_test_summary("top_matrix mean-row-kl setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_row_kl_divergence(&src, &dst, 1e-12, &value) ||
        fabs(value - ((0.5 * log(0.5 / 0.25) + 0.5 * log(0.5 / 0.75) + log(1.0 / 0.8)) / 2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix mean-row-kl", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_mean_row_kl_divergence(&src, &dst, 1e-12, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 0.5 ||
        src.data[2] != 1.0 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-row-kl p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_kl_divergence(&src, &dst, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-kl p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_mean_row_kl_divergence(&src, &dst, 1e-12, &dst.data[1]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.25 || dst.data[1] != 0.75 ||
        dst.data[2] != 0.8 || dst.data[3] != 0.2) {
        ml_print_test_summary("top_matrix mean-row-kl q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_kl_divergence(&src, &dst, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-kl q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

        /*
     * Test 120: mean_col_kl_divergence
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-kl p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-kl q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 1, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 0.25) ||
        !top_matrix_set(&dst, 1, 0, 0.75) ||
        !top_matrix_set(&dst, 0, 1, 0.8) ||
        !top_matrix_set(&dst, 1, 1, 0.2)) {
        ml_print_test_summary("top_matrix mean-col-kl setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_col_kl_divergence(&src, &dst, 1e-12, &value) ||
        fabs(value - ((0.5 * log(0.5 / 0.25) + 0.5 * log(0.5 / 0.75) + log(1.0 / 0.8)) / 2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix mean-col-kl", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_mean_col_kl_divergence(&src, &dst, 1e-12, &src.data[2]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 1.0 ||
        src.data[2] != 0.5 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-col-kl p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_kl_divergence(&src, &dst, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-kl p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_mean_col_kl_divergence(&src, &dst, 1e-12, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.25 || dst.data[1] != 0.8 ||
        dst.data[2] != 0.75 || dst.data[3] != 0.2) {
        ml_print_test_summary("top_matrix mean-col-kl q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_kl_divergence(&src, &dst, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-kl q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 121: row_js_divergence
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix row-js p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix row-js q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 0.5) ||
        !top_matrix_set(&src, 1, 0, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 1.0) ||
        !top_matrix_set(&dst, 0, 1, 0.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix row-js setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_js_divergence(&src, &dst, 0, 1e-12, &value) ||
        fabs(value - (0.5 * (0.5 * log(0.5 / 0.75) + 0.5 * log(0.5 / 0.25)) + 0.5 * log(1.0 / 0.75))) > 1e-12) {
        ml_print_test_summary("top_matrix row-js row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_js_divergence(&src, &dst, 1, 1e-12, &value) ||
        fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_matrix row-js row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_row_js_divergence(&src, &dst, 0, 1e-12, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 0.5 ||
        src.data[2] != 1.0 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix row-js p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_js_divergence(&src, &dst, 0, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix row-js p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_row_js_divergence(&src, &dst, 0, 1e-12, &dst.data[1]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 1.0 || dst.data[1] != 0.0 ||
        dst.data[2] != 1.0 || dst.data[3] != 0.0) {
        ml_print_test_summary("top_matrix row-js q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_js_divergence(&src, &dst, 0, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix row-js q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 122: col_js_divergence
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix col-js p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix col-js q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 1, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix col-js setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_js_divergence(&src, &dst, 0, 1e-12, &value) ||
        fabs(value - (0.5 * (0.5 * log(0.5 / 0.75) + 0.5 * log(0.5 / 0.25)) + 0.5 * log(1.0 / 0.75))) > 1e-12) {
        ml_print_test_summary("top_matrix col-js col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_js_divergence(&src, &dst, 1, 1e-12, &value) ||
        fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_matrix col-js col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_col_js_divergence(&src, &dst, 0, 1e-12, &src.data[2]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 1.0 ||
        src.data[2] != 0.5 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix col-js p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_js_divergence(&src, &dst, 0, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix col-js p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_col_js_divergence(&src, &dst, 0, 1e-12, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 1.0 || dst.data[1] != 1.0 ||
        dst.data[2] != 0.0 || dst.data[3] != 0.0) {
        ml_print_test_summary("top_matrix col-js q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_js_divergence(&src, &dst, 0, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix col-js q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 123: mean_row_js_divergence
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-js p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-js q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 0.5) ||
        !top_matrix_set(&src, 1, 0, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 1.0) ||
        !top_matrix_set(&dst, 0, 1, 0.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix mean-row-js setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_row_js_divergence(&src, &dst, 1e-12, &value) ||
        fabs(value - (0.5 * (0.5 * log(0.5 / 0.75) + 0.5 * log(0.5 / 0.25)) + 0.5 * log(1.0 / 0.75)) / 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix mean-row-js", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_mean_row_js_divergence(&src, &dst, 1e-12, &src.data[1]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 0.5 ||
        src.data[2] != 1.0 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-row-js p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_js_divergence(&src, &dst, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-js p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_mean_row_js_divergence(&src, &dst, 1e-12, &dst.data[1]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 1.0 || dst.data[1] != 0.0 ||
        dst.data[2] != 1.0 || dst.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-row-js q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_js_divergence(&src, &dst, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-js q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 124: mean_col_js_divergence
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-js p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-js q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 1, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix mean-col-js setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_col_js_divergence(&src, &dst, 1e-12, &value) ||
        fabs(value - (0.5 * (0.5 * log(0.5 / 0.75) + 0.5 * log(0.5 / 0.25)) + 0.5 * log(1.0 / 0.75)) / 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix mean-col-js", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_mean_col_js_divergence(&src, &dst, 1e-12, &src.data[2]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 1.0 ||
        src.data[2] != 0.5 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-col-js p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_js_divergence(&src, &dst, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-js p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_mean_col_js_divergence(&src, &dst, 1e-12, &dst.data[2]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 1.0 || dst.data[1] != 1.0 ||
        dst.data[2] != 0.0 || dst.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-col-js q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_js_divergence(&src, &dst, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-js q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

        /*
     * Test 125: mean_row_cross_entropy
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-cross-entropy p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-cross-entropy q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 0.5) ||
        !top_matrix_set(&src, 1, 0, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 0.25) ||
        !top_matrix_set(&dst, 0, 1, 0.75) ||
        !top_matrix_set(&dst, 1, 0, 0.8) ||
        !top_matrix_set(&dst, 1, 1, 0.2)) {
        ml_print_test_summary("top_matrix mean-row-cross-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_row_cross_entropy(&src, &dst, 1e-12, &value) ||
        fabs(value - ((-0.5 * log(0.25) - 0.5 * log(0.75) - log(0.8)) / 2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix mean-row-cross-entropy", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_mean_row_cross_entropy(&src, &dst, 1e-12, &src.data[0]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 0.5 ||
        src.data[2] != 1.0 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-row-cross-entropy p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_cross_entropy(&src, &dst, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-cross-entropy p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_mean_row_cross_entropy(&src, &dst, 1e-12, &dst.data[3]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.25 || dst.data[1] != 0.75 ||
        dst.data[2] != 0.8 || dst.data[3] != 0.2) {
        ml_print_test_summary("top_matrix mean-row-cross-entropy q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_cross_entropy(&src, &dst, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-cross-entropy q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 126: mean_col_cross_entropy
     */
    if (!top_matrix_create(&src, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-cross-entropy p create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-cross-entropy q create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 0.5) ||
        !top_matrix_set(&src, 1, 0, 0.5) ||
        !top_matrix_set(&src, 0, 1, 1.0) ||
        !top_matrix_set(&src, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 0, 0, 0.25) ||
        !top_matrix_set(&dst, 1, 0, 0.75) ||
        !top_matrix_set(&dst, 0, 1, 0.8) ||
        !top_matrix_set(&dst, 1, 1, 0.2)) {
        ml_print_test_summary("top_matrix mean-col-cross-entropy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_col_cross_entropy(&src, &dst, 1e-12, &value) ||
        fabs(value - ((-0.5 * log(0.25) - 0.5 * log(0.75) - log(0.8)) / 2.0)) > 1e-12) {
        ml_print_test_summary("top_matrix mean-col-cross-entropy", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_mean_col_cross_entropy(&src, &dst, 1e-12, &src.data[0]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 0.5 || src.data[1] != 1.0 ||
        src.data[2] != 0.5 || src.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-col-cross-entropy p-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_cross_entropy(&src, &dst, 1e-12, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 2u || src.cols != 2u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-cross-entropy p-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_mean_col_cross_entropy(&src, &dst, 1e-12, &dst.data[3]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 0.25 || dst.data[1] != 0.8 ||
        dst.data[2] != 0.75 || dst.data[3] != 0.2) {
        ml_print_test_summary("top_matrix mean-col-cross-entropy q-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_cross_entropy(&src, &dst, 1e-12, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 2u || dst.cols != 2u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-cross-entropy q-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 127: row_perplexity
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix row-perplexity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix row-perplexity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_perplexity(&mat, 0, 1e-12, &value) ||
        fabs(value - 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix row-perplexity row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_perplexity(&mat, 1, 1e-12, &value) ||
        fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix row-perplexity row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_perplexity(&mat, 0, 1e-12, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 0.5 ||
        mat.data[2] != 1.0 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix row-perplexity data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_perplexity(&mat, 0, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-perplexity object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 128: col_perplexity
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix col-perplexity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix col-perplexity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_perplexity(&mat, 0, 1e-12, &value) ||
        fabs(value - 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix col-perplexity col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_perplexity(&mat, 1, 1e-12, &value) ||
        fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix col-perplexity col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_perplexity(&mat, 0, 1e-12, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 1.0 ||
        mat.data[2] != 0.5 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix col-perplexity data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_perplexity(&mat, 0, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-perplexity object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 129: mean_row_perplexity
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-perplexity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix mean-row-perplexity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_row_perplexity(&mat, 1e-12, &value) ||
        fabs(value - 1.5) > 1e-12) {
        ml_print_test_summary("top_matrix mean-row-perplexity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_mean_row_perplexity(&mat, 1e-12, &mat.data[3]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 0.5 ||
        mat.data[2] != 1.0 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-row-perplexity data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_perplexity(&mat, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-perplexity object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 130: mean_col_perplexity
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-perplexity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix mean-col-perplexity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_col_perplexity(&mat, 1e-12, &value) ||
        fabs(value - 1.5) > 1e-12) {
        ml_print_test_summary("top_matrix mean-col-perplexity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_mean_col_perplexity(&mat, 1e-12, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 1.0 ||
        mat.data[2] != 0.5 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-col-perplexity data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_perplexity(&mat, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-perplexity object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 131: row_gini_impurity
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix row-gini create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix row-gini setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_gini_impurity(&mat, 0, 1e-12, &value) ||
        fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix row-gini row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_gini_impurity(&mat, 1, 1e-12, &value) ||
        fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_matrix row-gini row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_gini_impurity(&mat, 99, 1e-12, &value)) {
        ml_print_test_summary("top_matrix row-gini bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_gini_impurity(&mat, 0, 1e-12, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 0.5 ||
        mat.data[2] != 1.0 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix row-gini data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_gini_impurity(&mat, 0, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-gini object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 132: col_gini_impurity
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix col-gini create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix col-gini setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_gini_impurity(&mat, 0, 1e-12, &value) ||
        fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix col-gini col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_gini_impurity(&mat, 1, 1e-12, &value) ||
        fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_matrix col-gini col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_gini_impurity(&mat, 99, 1e-12, &value)) {
        ml_print_test_summary("top_matrix col-gini bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_gini_impurity(&mat, 0, 1e-12, &mat.data[1]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 1.0 ||
        mat.data[2] != 0.5 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix col-gini data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_gini_impurity(&mat, 0, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-gini object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 133: mean_row_gini_impurity
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix mean-row-gini create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix mean-row-gini setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_row_gini_impurity(&mat, 1e-12, &value) ||
        fabs(value - 0.25) > 1e-12) {
        ml_print_test_summary("top_matrix mean-row-gini", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_mean_row_gini_impurity(&mat, 1e-12, &mat.data[3]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 0.5 ||
        mat.data[2] != 1.0 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-row-gini data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_row_gini_impurity(&mat, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix mean-row-gini object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 134: mean_col_gini_impurity
     */
    if (!top_matrix_create(&mat, 2, 2)) {
        ml_print_test_summary("top_matrix mean-col-gini create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 1, 0, 0.5) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0)) {
        ml_print_test_summary("top_matrix mean-col-gini setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_mean_col_gini_impurity(&mat, 1e-12, &value) ||
        fabs(value - 0.25) > 1e-12) {
        ml_print_test_summary("top_matrix mean-col-gini", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_mean_col_gini_impurity(&mat, 1e-12, &mat.data[2]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 0.5 || mat.data[1] != 1.0 ||
        mat.data[2] != 0.5 || mat.data[3] != 0.0) {
        ml_print_test_summary("top_matrix mean-col-gini data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_mean_col_gini_impurity(&mat, 1e-12, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 2u || mat.cols != 2u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix mean-col-gini object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 135: row_one_hot_index
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix row-one-hot-index create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 0.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 1.0)) {
        ml_print_test_summary("top_matrix row-one-hot-index setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_one_hot_index(&mat, 0, &col_index) || col_index != 0) {
        ml_print_test_summary("top_matrix row-one-hot-index row 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_row_one_hot_index(&mat, 1, &col_index) || col_index != 1) {
        ml_print_test_summary("top_matrix row-one-hot-index row 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_row_one_hot_index(&mat, 0, (size_t*)&mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[4] != 1.0 || mat.data[8] != 1.0) {
        ml_print_test_summary("top_matrix row-one-hot-index data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_one_hot_index(&mat, 0, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix row-one-hot-index object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 2, 1, 1.0)) {
        ml_print_test_summary("top_matrix row-one-hot-index mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_row_one_hot_index(&mat, 2, &col_index)) {
        ml_print_test_summary("top_matrix row-one-hot-index rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 136: col_one_hot_index
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix col-one-hot-index create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 2, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 1.0)) {
        ml_print_test_summary("top_matrix col-one-hot-index setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_one_hot_index(&mat, 0, &row_index) || row_index != 0) {
        ml_print_test_summary("top_matrix col-one-hot-index col 0", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_col_one_hot_index(&mat, 1, &row_index) || row_index != 1) {
        ml_print_test_summary("top_matrix col-one-hot-index col 1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_col_one_hot_index(&mat, 0, (size_t*)&mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[4] != 1.0 || mat.data[8] != 1.0) {
        ml_print_test_summary("top_matrix col-one-hot-index data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_one_hot_index(&mat, 0, (size_t*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix col-one-hot-index object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 1, 2, 1.0)) {
        ml_print_test_summary("top_matrix col-one-hot-index mutate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_col_one_hot_index(&mat, 2, &row_index)) {
        ml_print_test_summary("top_matrix col-one-hot-index rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 137: count_correct_one_hot_argmax
     */
    if (!top_matrix_create(&src, 3, 3)) {
        ml_print_test_summary("top_matrix count-correct scores create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 3, 3)) {
        ml_print_test_summary("top_matrix count-correct targets create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 4.0) ||
        !top_matrix_set(&src, 0, 2, 2.0) ||
        !top_matrix_set(&src, 1, 0, 5.0) ||
        !top_matrix_set(&src, 1, 1, 1.0) ||
        !top_matrix_set(&src, 1, 2, 0.0) ||
        !top_matrix_set(&src, 2, 0, 1.0) ||
        !top_matrix_set(&src, 2, 1, 2.0) ||
        !top_matrix_set(&src, 2, 2, 3.0) ||
        !top_matrix_set(&dst, 0, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 0, 2, 0.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 1, 2, 0.0) ||
        !top_matrix_set(&dst, 2, 0, 0.0) ||
        !top_matrix_set(&dst, 2, 1, 1.0) ||
        !top_matrix_set(&dst, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix count-correct setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_count_correct_one_hot_argmax(&src, &dst, &count_value) ||
        count_value != 2) {
        ml_print_test_summary("top_matrix count-correct", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_count_correct_one_hot_argmax(&src, &dst,
                                                (size_t*)&src.data[4]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[4] != 1.0 || src.data[8] != 3.0) {
        ml_print_test_summary("top_matrix count-correct scores-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_count_correct_one_hot_argmax(&src, &dst, (size_t*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 3u || src.cols != 3u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix count-correct scores-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_count_correct_one_hot_argmax(&src, &dst,
                                                (size_t*)&dst.data[7]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[1] != 1.0 || dst.data[3] != 1.0 || dst.data[7] != 1.0) {
        ml_print_test_summary("top_matrix count-correct targets-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_count_correct_one_hot_argmax(&src, &dst, (size_t*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 3u || dst.cols != 3u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix count-correct targets-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 138: count_incorrect_one_hot_argmax
     */
    if (!top_matrix_create(&src, 3, 3)) {
        ml_print_test_summary("top_matrix count-incorrect scores create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 3, 3)) {
        ml_print_test_summary("top_matrix count-incorrect targets create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 4.0) ||
        !top_matrix_set(&src, 0, 2, 2.0) ||
        !top_matrix_set(&src, 1, 0, 5.0) ||
        !top_matrix_set(&src, 1, 1, 1.0) ||
        !top_matrix_set(&src, 1, 2, 0.0) ||
        !top_matrix_set(&src, 2, 0, 1.0) ||
        !top_matrix_set(&src, 2, 1, 2.0) ||
        !top_matrix_set(&src, 2, 2, 3.0) ||
        !top_matrix_set(&dst, 0, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 0, 2, 0.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 1, 2, 0.0) ||
        !top_matrix_set(&dst, 2, 0, 0.0) ||
        !top_matrix_set(&dst, 2, 1, 1.0) ||
        !top_matrix_set(&dst, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix count-incorrect setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_count_incorrect_one_hot_argmax(&src, &dst, &count_value) ||
        count_value != 1) {
        ml_print_test_summary("top_matrix count-incorrect", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_count_incorrect_one_hot_argmax(&src, &dst,
                                                  (size_t*)&src.data[4]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[4] != 1.0 || src.data[8] != 3.0) {
        ml_print_test_summary("top_matrix count-incorrect scores-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_count_incorrect_one_hot_argmax(&src, &dst,
                                                  (size_t*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 3u || src.cols != 3u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix count-incorrect scores-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_count_incorrect_one_hot_argmax(&src, &dst,
                                                  (size_t*)&dst.data[7]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[1] != 1.0 || dst.data[3] != 1.0 || dst.data[7] != 1.0) {
        ml_print_test_summary("top_matrix count-incorrect targets-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_count_incorrect_one_hot_argmax(&src, &dst,
                                                  (size_t*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 3u || dst.cols != 3u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix count-incorrect targets-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 139: error_rate_one_hot_argmax
     */
    if (!top_matrix_create(&src, 3, 3)) {
        ml_print_test_summary("top_matrix error-rate scores create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 3, 3)) {
        ml_print_test_summary("top_matrix error-rate targets create", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 4.0) ||
        !top_matrix_set(&src, 0, 2, 2.0) ||
        !top_matrix_set(&src, 1, 0, 5.0) ||
        !top_matrix_set(&src, 1, 1, 1.0) ||
        !top_matrix_set(&src, 1, 2, 0.0) ||
        !top_matrix_set(&src, 2, 0, 1.0) ||
        !top_matrix_set(&src, 2, 1, 2.0) ||
        !top_matrix_set(&src, 2, 2, 3.0) ||
        !top_matrix_set(&dst, 0, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 0, 2, 0.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 1, 2, 0.0) ||
        !top_matrix_set(&dst, 2, 0, 0.0) ||
        !top_matrix_set(&dst, 2, 1, 1.0) ||
        !top_matrix_set(&dst, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix error-rate setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_error_rate_one_hot_argmax(&src, &dst, &value) ||
        fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix error-rate", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_matrix_error_rate_one_hot_argmax(&src, &dst, &src.data[4]) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[4] != 1.0 || src.data[8] != 3.0) {
        ml_print_test_summary("top_matrix error-rate scores-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_error_rate_one_hot_argmax(&src, &dst, (double*)&src) ||
        !top_matrix_is_valid(&src) || src.rows != 3u || src.cols != 3u ||
        src.data != original_data) {
        ml_print_test_summary("top_matrix error-rate scores-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_matrix_error_rate_one_hot_argmax(&src, &dst, &dst.data[7]) ||
        !top_matrix_is_valid(&dst) || dst.data != original_data ||
        dst.data[1] != 1.0 || dst.data[3] != 1.0 || dst.data[7] != 1.0) {
        ml_print_test_summary("top_matrix error-rate targets-data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_error_rate_one_hot_argmax(&src, &dst, (double*)&dst) ||
        !top_matrix_is_valid(&dst) || dst.rows != 3u || dst.cols != 3u ||
        dst.data != original_data) {
        ml_print_test_summary("top_matrix error-rate targets-object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

        /*
     * Test 140: confusion_matrix_one_hot_argmax
     */
    if (!top_matrix_create(&src, 3, 3)) {
        ml_print_test_summary("top_matrix confusion create scores", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_create(&dst, 3, 3)) {
        ml_print_test_summary("top_matrix confusion create targets", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        return ML_STATUS_ERROR;
    }

    top_matrix_set_empty(&product);

    if (!top_matrix_set(&src, 0, 0, 1.0) ||
        !top_matrix_set(&src, 0, 1, 4.0) ||
        !top_matrix_set(&src, 0, 2, 2.0) ||
        !top_matrix_set(&src, 1, 0, 5.0) ||
        !top_matrix_set(&src, 1, 1, 1.0) ||
        !top_matrix_set(&src, 1, 2, 0.0) ||
        !top_matrix_set(&src, 2, 0, 1.0) ||
        !top_matrix_set(&src, 2, 1, 2.0) ||
        !top_matrix_set(&src, 2, 2, 3.0) ||
        !top_matrix_set(&dst, 0, 0, 0.0) ||
        !top_matrix_set(&dst, 0, 1, 1.0) ||
        !top_matrix_set(&dst, 0, 2, 0.0) ||
        !top_matrix_set(&dst, 1, 0, 1.0) ||
        !top_matrix_set(&dst, 1, 1, 0.0) ||
        !top_matrix_set(&dst, 1, 2, 0.0) ||
        !top_matrix_set(&dst, 2, 0, 0.0) ||
        !top_matrix_set(&dst, 2, 1, 1.0) ||
        !top_matrix_set(&dst, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix confusion setup", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_matrix_one_hot_argmax(&product, &src, &dst)) {
        ml_print_test_summary("top_matrix confusion build", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (product.rows != 3 || product.cols != 3) {
        ml_print_test_summary("top_matrix confusion shape", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        top_matrix_destroy(&product);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_get(&product, 0, 0, &value) || value != 1.0 ||
        !top_matrix_get(&product, 0, 1, &value) || value != 0.0 ||
        !top_matrix_get(&product, 0, 2, &value) || value != 0.0 ||
        !top_matrix_get(&product, 1, 0, &value) || value != 0.0 ||
        !top_matrix_get(&product, 1, 1, &value) || value != 1.0 ||
        !top_matrix_get(&product, 1, 2, &value) || value != 1.0 ||
        !top_matrix_get(&product, 2, 0, &value) || value != 0.0 ||
        !top_matrix_get(&product, 2, 1, &value) || value != 0.0 ||
        !top_matrix_get(&product, 2, 2, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix confusion verification", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        top_matrix_destroy(&product);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&product);

    if (top_matrix_confusion_matrix_one_hot_argmax(&src, &src, &dst) ||
        !top_matrix_is_valid(&src) || src.data[0] != 1.0 ||
        src.data[8] != 3.0) {
        ml_print_test_summary("top_matrix confusion scores-alias rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_matrix_one_hot_argmax(&dst, &src, &dst) ||
        !top_matrix_is_valid(&dst) || dst.data[1] != 1.0 ||
        dst.data[7] != 1.0) {
        ml_print_test_summary("top_matrix confusion targets-alias rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    product = src;
    original_data = src.data;
    if (top_matrix_confusion_matrix_one_hot_argmax(&product, &src, &dst) ||
        !top_matrix_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[8] != 3.0) {
        ml_print_test_summary("top_matrix confusion shared-owner rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&product);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }
    top_matrix_set_empty(&product);

    product.rows = 1u;
    product.cols = 1u;
    product.data = NULL;
    if (top_matrix_confusion_matrix_one_hot_argmax(&product, &src, &dst) ||
        product.rows != 1u || product.cols != 1u || product.data != NULL ||
        !top_matrix_is_valid(&src) || !top_matrix_is_valid(&dst)) {
        ml_print_test_summary("top_matrix confusion invalid-dst rejection", ML_STATUS_ERROR);
        top_matrix_set_empty(&product);
        top_matrix_destroy(&src);
        top_matrix_destroy(&dst);
        return ML_STATUS_ERROR;
    }
    top_matrix_set_empty(&product);

    top_matrix_destroy(&src);
    top_matrix_destroy(&dst);

    /*
     * Test 141: confusion_trace
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-trace create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix confusion-trace setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_trace(&mat, &value) || fabs(value - 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-trace", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_trace(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[4] != 1.0 || mat.data[5] != 1.0 ||
        mat.data[8] != 0.0) {
        ml_print_test_summary("top_matrix confusion-trace data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_trace(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-trace object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 142: confusion_total
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-total create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix confusion-total setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_total(&mat, &value) || fabs(value - 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-total", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_total(&mat, &mat.data[5]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[4] != 1.0 || mat.data[5] != 1.0 ||
        mat.data[8] != 0.0) {
        ml_print_test_summary("top_matrix confusion-total data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_total(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-total object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 143: confusion_accuracy
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-accuracy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix confusion-accuracy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_accuracy(&mat, &value) ||
        fabs(value - (2.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-accuracy", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_accuracy(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[4] != 1.0 || mat.data[5] != 1.0 ||
        mat.data[8] != 0.0) {
        ml_print_test_summary("top_matrix confusion-accuracy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_accuracy(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-accuracy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 6e307) ||
        !top_matrix_confusion_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-accuracy large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 144: confusion_error_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-error-rate create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 0.0) ||
        !top_matrix_set(&mat, 2, 2, 0.0)) {
        ml_print_test_summary("top_matrix confusion-error-rate setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_error_rate(&mat, &value) ||
        fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-error-rate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_error_rate(&mat, &mat.data[5]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 1.0 || mat.data[4] != 1.0 || mat.data[5] != 1.0 ||
        mat.data[8] != 0.0) {
        ml_print_test_summary("top_matrix confusion-error-rate data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_error_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-error-rate object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 6e307) ||
        !top_matrix_confusion_error_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (2.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-error-rate large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 145: confusion_row_sum
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-row-sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-row-sum setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_row_sum(&mat, 1, &value) || fabs(value - 6.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-row-sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_row_sum(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix confusion-row-sum bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_row_sum(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-row-sum data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_row_sum(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-row-sum object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 146: confusion_col_sum
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-col-sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-col-sum setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_col_sum(&mat, 1, &value) || fabs(value - 5.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-col-sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_col_sum(&mat, 99, &value)) {
        ml_print_test_summary("top_matrix confusion-col-sum bounds rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_col_sum(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-col-sum data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_col_sum(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-col-sum object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 147: confusion_precision_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-precision create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-precision setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_precision_for_class(&mat, 1, &value) ||
        fabs(value - 0.6) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-precision", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_precision_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-precision data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_precision_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-precision object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 0, 1e308) ||
        !top_matrix_confusion_precision_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-precision large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_precision_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-precision cancellation compensation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_confusion_markedness_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-precision markedness cancellation connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 1, 0, -1e-20) ||
        !top_matrix_confusion_precision_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_confusion_precision_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-precision signed residual and exact zero", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 148: confusion_recall_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-recall create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-recall setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_recall_for_class(&mat, 1, &value) ||
        fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-recall", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_recall_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-recall data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_recall_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-recall object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_confusion_recall_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-recall large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_recall_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-recall cancellation compensation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_confusion_balanced_accuracy_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 5e19 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-recall balanced-accuracy cancellation connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 1, -1e-20) ||
        !top_matrix_confusion_recall_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_confusion_recall_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-recall signed residual and exact zero", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 149: confusion_f1_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-f1 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-f1 setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_f1_for_class(&mat, 1, &value) ||
        fabs(value - 0.5454545454545454) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-f1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_f1_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-f1 data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_f1_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-f1 object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-300) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_confusion_f1_for_class(&mat, 0, &value) ||
        !isfinite(value) || value == 0.0 ||
        fabs((value / 1e-300) - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-f1 tiny-metric stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e308) ||
        !top_matrix_confusion_f1_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 2e-308 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-f1 unequal-magnitude precision", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_confusion_f1_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 2e-308 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-f1 unequal-magnitude recall", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -2.0) ||
        !top_matrix_confusion_f1_for_class(&mat, 0, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 1, -3.0) ||
        !top_matrix_confusion_f1_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value + 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-f1 signed harmonic mean", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 150: confusion_true_positive_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-tp create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-tp setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_true_positive_for_class(&mat, 1, &value) ||
        fabs(value - 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-tp", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_true_positive_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-tp data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_true_positive_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-tp object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 151: confusion_false_positive_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-fp create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-fp setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_false_positive_for_class(&mat, 1, &value) ||
        fabs(value - 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fp", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_false_positive_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-fp data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_false_positive_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-fp object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 0, 5e307) ||
        !top_matrix_set(&mat, 2, 0, 5e307) ||
        !top_matrix_confusion_false_positive_for_class(&mat, 0, &value) ||
        !isfinite(value) || value != 1e308) {
        ml_print_test_summary("top_matrix confusion-fp avoids predicted-count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 152: confusion_false_negative_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-fn create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-fn setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_false_negative_for_class(&mat, 1, &value) ||
        fabs(value - 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fn", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_false_negative_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-fn data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_false_negative_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-fn object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 5e307) ||
        !top_matrix_set(&mat, 0, 2, 5e307) ||
        !top_matrix_confusion_false_negative_for_class(&mat, 0, &value) ||
        !isfinite(value) || value != 1e308) {
        ml_print_test_summary("top_matrix confusion-fn avoids actual-count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 153: confusion_true_negative_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-tn create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-tn setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_true_negative_for_class(&mat, 1, &value) ||
        fabs(value - 9.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-tn", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_true_negative_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-tn data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_true_negative_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-tn object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 5e307) ||
        !top_matrix_set(&mat, 0, 2, 5e307) ||
        !top_matrix_set(&mat, 1, 0, 5e307) ||
        !top_matrix_set(&mat, 2, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_true_negative_for_class(&mat, 0, &value) ||
        !isfinite(value) || value != 1e308) {
        ml_print_test_summary("top_matrix confusion-tn avoids total-count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 154: confusion_specificity_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-specificity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-specificity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_specificity_for_class(&mat, 1, &value) ||
        fabs(value - (9.0 / 11.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-specificity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_specificity_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-specificity data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_specificity_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-specificity object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 5e307) ||
        !top_matrix_set(&mat, 2, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_specificity_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-specificity large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_specificity_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_specificity_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_specificity_for_class(&mat, 2, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-specificity count-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e-308) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_confusion_specificity_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-specificity unused-row scale isolation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 1, 0, -1e308) ||
        !top_matrix_set(&mat, 2, 0, -1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_specificity_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-specificity scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 1e-20) ||
        !top_matrix_confusion_specificity_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-specificity denominator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_confusion_macro_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-specificity macro residual connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 2, 2, -1e-20) ||
        !top_matrix_confusion_specificity_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 2, 2, 0.0) ||
        !top_matrix_confusion_specificity_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-specificity signed residual and exact zero", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 155: confusion_negative_predictive_value_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-npv create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-npv setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_negative_predictive_value_for_class(&mat, 1, &value) ||
        fabs(value - 0.75) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-npv", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_negative_predictive_value_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-npv data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_negative_predictive_value_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-npv object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 5e307) ||
        !top_matrix_set(&mat, 0, 2, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-npv large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 2, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-npv count-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-npv aggregate count-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e-308) ||
        !top_matrix_set(&mat, 1, 0, 1e308) ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-npv unused-column scale isolation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_set(&mat, 0, 2, -1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-npv scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 1e-20) ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-npv denominator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_confusion_macro_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-npv macro residual connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 2, 2, -1e-20) ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 2, 2, 0.0) ||
        !top_matrix_confusion_negative_predictive_value_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-npv signed residual and exact zero", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 156: confusion_false_discovery_rate_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-fdr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-fdr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_false_discovery_rate_for_class(&mat, 1, &value) ||
        fabs(value - 0.4) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fdr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_false_discovery_rate_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-fdr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_false_discovery_rate_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-fdr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 0, 5e307) ||
        !top_matrix_set(&mat, 2, 0, 5e307) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fdr large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 2, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_macro_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fdr count-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e-308) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fdr unused-column scale isolation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fdr small-rate preservation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 0, -1e308) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-fdr scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fdr denominator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_confusion_macro_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fdr macro residual connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 1, 0, -1e-20) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        !top_matrix_confusion_false_discovery_rate_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-fdr signed residual and exact zero", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 157: confusion_false_negative_rate_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-fnr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-fnr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_false_negative_rate_for_class(&mat, 1, &value) ||
        fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fnr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_false_negative_rate_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-fnr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_false_negative_rate_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-fnr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 5e307) ||
        !top_matrix_set(&mat, 0, 2, 5e307) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fnr large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 2, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_macro_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fnr count-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e-308) ||
        !top_matrix_set(&mat, 1, 0, 1e308) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fnr unused-row scale isolation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fnr small-rate preservation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-fnr scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fnr denominator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_confusion_macro_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fnr macro residual connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 1, -1e-20) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_confusion_false_negative_rate_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-fnr signed residual and exact zero", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 158: confusion_false_positive_rate_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-fpr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-fpr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_false_positive_rate_for_class(&mat, 1, &value) ||
        fabs(value - (2.0 / 11.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fpr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_false_positive_rate_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-fpr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_false_positive_rate_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-fpr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 5e307) ||
        !top_matrix_set(&mat, 2, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fpr large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 2, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_macro_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fpr count-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e-308) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fpr unused-row scale isolation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fpr small-rate preservation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 1, 0, -1e308) ||
        !top_matrix_set(&mat, 2, 0, -1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-fpr scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 1e-20) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fpr denominator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_confusion_macro_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e20 + 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fpr macro residual connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 2, 2, -1e-20) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 2, 2, 0.0) ||
        !top_matrix_confusion_false_positive_rate_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-fpr signed residual and exact zero", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 159: confusion_balanced_accuracy_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-balanced-accuracy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-balanced-accuracy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_balanced_accuracy_for_class(&mat, 1, &value) ||
        fabs(value - (29.0 / 44.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-balanced-accuracy", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_balanced_accuracy_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-balanced-accuracy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_balanced_accuracy_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-balanced-accuracy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Both class-zero rates approach 1e308; their mean still fits. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_balanced_accuracy_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 2, -1e-308) ||
        !top_matrix_set(&mat, 1, 2, -1e-308) ||
        !top_matrix_confusion_balanced_accuracy_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-balanced-accuracy signed finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* Halving each smallest positive double first would erase both rates. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_balanced_accuracy_for_class(&mat, 0, &value) ||
        value != nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-balanced-accuracy equal subnormal rates", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 160: confusion_macro_precision
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-precision create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-precision setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_precision(&mat, &value) ||
        fabs(value - (74.0 / 105.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-precision", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_precision(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-precision data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_precision(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-precision object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 1, 1e-308) ||
        !top_matrix_confusion_macro_precision(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-precision finite average overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-20) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_set(&mat, 1, 2, -1e-20) ||
        !top_matrix_set(&mat, 2, 2, 1.0) ||
        !top_matrix_confusion_macro_precision(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-precision metric cancellation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 161: confusion_macro_recall
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-recall create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-recall setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_recall(&mat, &value) ||
        fabs(value - (32.0 / 45.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-recall", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_recall(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-recall data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_recall(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-recall object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_macro_recall(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-recall finite average overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-20) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 1, -1e-20) ||
        !top_matrix_set(&mat, 2, 2, 1.0) ||
        !top_matrix_confusion_macro_recall(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-recall metric cancellation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 162: confusion_macro_f1
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-f1 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-f1 setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_f1(&mat, &value) ||
        fabs(value - ((10.0 / 13.0 + 6.0 / 11.0 + 4.0 / 5.0) / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-f1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_f1(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-f1 data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_f1(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-f1 object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 4, 4) ||
        !top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_set(&mat, 1, 3, 1e-308) ||
        !top_matrix_set(&mat, 3, 1, 1e-308) ||
        !top_matrix_confusion_macro_f1(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-f1 finite average overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 7, 7) ||
        !top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-20) ||
        !top_matrix_set(&mat, 2, 0, 1e-20) ||
        !top_matrix_set(&mat, 3, 3, 1.0) ||
        !top_matrix_set(&mat, 4, 4, 1.0) ||
        !top_matrix_set(&mat, 4, 5, -1.0) ||
        !top_matrix_set(&mat, 5, 4, -1.0) ||
        !top_matrix_set(&mat, 4, 6, -1e-20) ||
        !top_matrix_set(&mat, 6, 4, -1e-20) ||
        !top_matrix_confusion_macro_f1(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 7.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-f1 metric cancellation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 163: confusion_micro_precision
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-precision create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-precision setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_precision(&mat, &value) ||
        fabs(value - (12.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-precision", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_precision(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-precision data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_precision(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-precision object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_micro_precision(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-precision large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_precision(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-precision per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_precision(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_confusion_micro_precision(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-precision scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, -1e308) ||
        !top_matrix_confusion_micro_precision(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-precision signed total", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 164: confusion_micro_recall
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-recall create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-recall setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_recall(&mat, &value) ||
        fabs(value - (12.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-recall", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_recall(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-recall data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_recall(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-recall object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_micro_recall(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-recall large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_recall(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-recall per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 0, 2, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 7.0) ||
        !top_matrix_confusion_micro_recall(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 17.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-recall asymmetric aggregation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_recall(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_confusion_micro_recall(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-recall scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, -1e308) ||
        !top_matrix_confusion_micro_recall(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-recall signed total", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 165: confusion_micro_f1
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-f1 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-f1 setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_f1(&mat, &value) ||
        fabs(value - (12.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-f1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_f1(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-f1 data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_f1(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-f1 object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-300) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_confusion_micro_f1(&mat, &value) ||
        !isfinite(value) || value == 0.0 ||
        fabs((value / 1e-300) - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-f1 tiny-metric stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_f1(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-f1 count-overflow connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 0, 2, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 7.0) ||
        !top_matrix_confusion_micro_f1(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 17.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-f1 asymmetric aggregation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_f1(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_confusion_micro_f1(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_confusion_micro_f1(&mat, &value) ||
        value != -1.0) {
        ml_print_test_summary("top_matrix confusion-micro-f1 zero and signed ratio", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 166: confusion_macro_specificity
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-specificity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-specificity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_specificity(&mat, &value) ||
        fabs(value - (337.0 / 396.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-specificity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_specificity(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-specificity data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_specificity(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-specificity object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-macro-specificity range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Scores near [1e308, 1e308, 1, 0] have a finite mean. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 1, -1.0) ||
        !top_matrix_set(&mat, 2, 2, 2.0) ||
        !top_matrix_set(&mat, 3, 3, 1e-308) ||
        !top_matrix_confusion_macro_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-specificity finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* Scores near [1e20, 1, -1e20, 0] retain the middle score. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 3, 3, 1e-20) ||
        !top_matrix_confusion_macro_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.25) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-specificity signed average residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 167: confusion_macro_balanced_accuracy
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-balanced-accuracy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-balanced-accuracy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_balanced_accuracy(&mat, &value) ||
        fabs(value - (1031.0 / 1320.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-balanced-accuracy", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_balanced_accuracy(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-balanced-accuracy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_balanced_accuracy(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-balanced-accuracy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Corrected per-class rates fit, but their unscaled sum does not. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_macro_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 2, -1e-308) ||
        !top_matrix_set(&mat, 1, 2, -1e-308) ||
        !top_matrix_confusion_macro_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-balanced-accuracy signed finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_macro_balanced_accuracy(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-macro-balanced-accuracy zero scale", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 168: confusion_weighted_precision
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-precision create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-precision setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_precision(&mat, &value) ||
        fabs(value - (416.0 / 595.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-precision", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_precision(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-precision data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_precision(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-precision object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Unit class precisions retain a positive, cancelling support total. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        value != 1.0) {
        ml_print_test_summary("top_matrix confusion-weighted-precision support and numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_precision(&mat, &value) || value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_precision(&mat, &value) || value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-precision nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Product near 1e-400 divided by support 1e-200 remains representable. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 2, -1.0) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-precision underflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* A nonzero subnormal product near 4e-324 must not set quotient precision. */
    if (!top_matrix_set(&mat, 0, 0, 2e-162) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 2, -1.0) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-precision subnormal product precision", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class zero has support 2 and precision near +/-1e308; total support is 2. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 2, 0, -1e-308) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-precision overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-precision large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-precision row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 7, 7)) {
        ml_print_test_summary("top_matrix confusion-weighted-precision fallback create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Two independent blocks contribute opposite overflowing products.
     * Zero-support and zero-precision classes must not affect alignment. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_set(&mat, 4, 4, 1.0) ||
        !top_matrix_set(&mat, 4, 5, 1.0) ||
        !top_matrix_set(&mat, 5, 4, -1.0) ||
        !top_matrix_set(&mat, 5, 5, 1.0) ||
        !top_matrix_set(&mat, 6, 4, -1e-308) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-precision cancelling overflow and zero products", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* The unit term lies between the opposite huge terms: numerator 1,
     * total support 5. Compensation must retain the aligned tiny term. */
    if (!top_matrix_set(&mat, 3, 3, 1.0) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-precision overflow fallback residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* A genuinely nonfinite class precision must not enter the finite fallback. */
    if (!top_matrix_set(&mat, 2, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_precision(&mat, &value) || !isnan(value)) {
        ml_print_test_summary("top_matrix confusion-weighted-precision nonfinite metric propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 169: confusion_weighted_f1
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_f1(&mat, &value) ||
        fabs(value - (1700.0 / 2431.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-f1", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_f1(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_f1(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Unit class F1 scores retain a positive, cancelling support total. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_f1(&mat, &value) || value != 1.0) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 support and numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_f1(&mat, &value) || value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_f1(&mat, &value) || value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* The product is near 2e-400, but the final quotient is near 2e-200. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 2, -1.0) ||
        !top_matrix_confusion_weighted_f1(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 2.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_confusion_weighted_f1(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 underflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Product near 8e-324 is nonzero but heavily rounded without fallback. */
    if (!top_matrix_set(&mat, 0, 0, 2e-162) ||
        !top_matrix_confusion_weighted_f1(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 + 2.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 2, -1.0) ||
        !top_matrix_confusion_weighted_f1(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 - 2.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 subnormal product precision", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_f1(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_f1(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-f1 row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 170: confusion_weighted_recall
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-recall create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-recall setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_recall(&mat, &value) ||
        fabs(value - (12.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-recall", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_recall(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-recall data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_recall(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-recall object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_recall(&mat, &value) || value != 1.0) {
        ml_print_test_summary("top_matrix confusion-weighted-recall cancellation residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* A tiny row support cancels before an overflowing recall is formed. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_weighted_recall(&mat, &value) || value != 2.0 ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_confusion_weighted_recall(&mat, &value) || value != 1.0) {
        ml_print_test_summary("top_matrix confusion-weighted-recall overflowing ratio and zero support", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Negative row support is included when total support remains positive. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 2.0) ||
        !top_matrix_confusion_weighted_recall(&mat, &value) || value != 1.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_confusion_weighted_recall(&mat, &value) || value != -0.5) {
        ml_print_test_summary("top_matrix confusion-weighted-recall signed support and result", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_fill(&mat, 0.0) ||
        top_matrix_confusion_weighted_recall(&mat, &value) || value != 123.0 ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        top_matrix_confusion_weighted_recall(&mat, &value) || value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_recall(&mat, &value) || value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-recall nonpositive total unchanged output", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_recall(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-recall large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_recall(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-recall row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 171: confusion_weighted_specificity
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_specificity(&mat, &value) ||
        fabs(value - (1901.0 / 2244.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_specificity(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_specificity(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Positive total support survives cancellation; class one specificity is zero. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity support residual and zero class", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_specificity(&mat, &value) || value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_specificity(&mat, &value) || value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Support 2 times specificity near +/-1e308 overflows before division. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 2, -1e-308) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Nonfinite class metrics retain propagation, unlike finite-product overflow. */
    if (!top_matrix_set(&mat, 1, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) ||
        !isinf(value) || value < 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 6e307) ||
        !top_matrix_set(&mat, 1, 1, 6e307) ||
        !top_matrix_set(&mat, 2, 2, 6e307) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value - (2.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity numerator residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* All four specificities are one. Both sums must retain the two tiny rows. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, 1e-20) ||
        !top_matrix_set(&mat, 3, 3, -1.0) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) || value != 1.0) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Only class zero contributes: support a, specificity b/(1+b).
     * With a=b=2e-162, the final result rounds to the smallest subnormal. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 2e-162) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 2e-162) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -2e-162) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) ||
        value != -nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity signed subnormal result", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* A product near 1e-400 really is below the final representable range. */
    if (!top_matrix_set(&mat, 0, 1, 1e-200) ||
        !top_matrix_set(&mat, 1, 1, 1e-200) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) || value != 0.0 ||
        !top_matrix_set(&mat, 1, 1, -1e-200) ||
        !top_matrix_confusion_weighted_specificity(&mat, &value) || value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-specificity genuine result underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 172: confusion_weighted_balanced_accuracy
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_balanced_accuracy(&mat, &value) ||
        fabs(value - (3485.0 / 4488.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_balanced_accuracy(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_balanced_accuracy(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Scores [1, 0.5, 1] retain half the positive support residual. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_balanced_accuracy(&mat, &value) || value != 0.5) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy numerator and support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_balanced_accuracy(&mat, &value) || value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_balanced_accuracy(&mat, &value) || value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 6e307) ||
        !top_matrix_set(&mat, 1, 1, 6e307) ||
        !top_matrix_set(&mat, 2, 2, 6e307) ||
        !top_matrix_confusion_weighted_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy product range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Class zero support is 4 and its score approaches +/-5e307. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 1.0) ||
        !top_matrix_set(&mat, 0, 3, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_weighted_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 0.5) > 1e-12 ||
        !top_matrix_set(&mat, 1, 2, -1e-308) ||
        !top_matrix_confusion_weighted_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-balanced-accuracy overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 173: confusion_macro_negative_predictive_value
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-npv create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-npv setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_negative_predictive_value(&mat, &value) ||
        fabs(value - (77.0 / 90.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-npv", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_negative_predictive_value(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-npv data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_negative_predictive_value(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-npv object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-macro-npv range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Transposed specificity fixture: NPV scores near [1e308, 1e308, 1, 0]. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_set(&mat, 1, 2, -1.0) ||
        !top_matrix_set(&mat, 2, 2, 2.0) ||
        !top_matrix_set(&mat, 3, 3, 1e-308) ||
        !top_matrix_confusion_macro_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-npv finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* NPV scores near [1e20, 1, -1e20, 0] retain the middle score. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 3, 3, 1e-20) ||
        !top_matrix_confusion_macro_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.25) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-npv signed average residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 174: confusion_macro_false_positive_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-fpr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-fpr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_false_positive_rate(&mat, &value) ||
        fabs(value - (59.0 / 396.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fpr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_false_positive_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-fpr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_false_positive_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-fpr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-macro-fpr range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Rates near [-1e308, -1e308, 0, 0] have a finite mean. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 1, -1.0) ||
        !top_matrix_set(&mat, 2, 2, 2.0) ||
        !top_matrix_set(&mat, 3, 3, 1e-308) ||
        !top_matrix_confusion_macro_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fpr finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* Rates near [-1e20, 1, 1e20, 0] retain the middle score. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 3, 0, -1.0) ||
        !top_matrix_set(&mat, 3, 1, 1e-20) ||
        !top_matrix_set(&mat, 3, 2, 1.0) ||
        !top_matrix_confusion_macro_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.25) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fpr signed average residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

        /*
     * Test 175: confusion_weighted_negative_predictive_value
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-npv create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-npv setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        fabs(value - (869.0 / 1020.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-npv", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_negative_predictive_value(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-npv data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_negative_predictive_value(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-npv object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class NPV scores [1, 0, 1] yield zero over a positive residual support. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-npv support residual and zero class", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-npv nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class zero support 2 times NPV near -/+1e308 overflows before division. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 2, -1e-308) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-npv overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* A genuinely infinite class NPV must not enter the finite-product fallback. */
    if (!top_matrix_set(&mat, 1, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isinf(value) || value > 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-npv nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 6e307) ||
        !top_matrix_set(&mat, 1, 1, 6e307) ||
        !top_matrix_set(&mat, 2, 2, 6e307) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-npv large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - (2.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-npv row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-npv residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Every class NPV is one; both weighted numerator and support retain 2e-20. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, 1e-20) ||
        !top_matrix_set(&mat, 3, 3, -1.0) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-npv numerator and support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Row supports are [a, 0, 0, 0]; NPV zero is b/(1+a+b).
     * The product a*b underflows, but division by total support a recovers b. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-200) ||
        !top_matrix_set(&mat, 1, 0, -1e-200) ||
        !top_matrix_set(&mat, 1, 1, 1e-200) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, 1e-200) ||
        !top_matrix_set(&mat, 1, 1, -1e-200) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-npv zero-rounded product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* A nonzero subnormal product also loses precision before final division. */
    if (!top_matrix_set(&mat, 0, 2, 2e-162) ||
        !top_matrix_set(&mat, 1, 0, -2e-162) ||
        !top_matrix_set(&mat, 1, 1, 2e-162) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, 2e-162) ||
        !top_matrix_set(&mat, 1, 1, -2e-162) ||
        !top_matrix_confusion_weighted_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-npv subnormal product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 176: confusion_weighted_false_positive_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        fabs(value - (343.0 / 2244.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_false_positive_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_false_positive_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Compensated support retains the positive residual between +1 and -1. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class zero support is 2 and FPR is -1/epsilon: the product
     * overflows although the weighted quotient remains representable. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 2, -1e-308) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 1, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        !isinf(value) || value > 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e307) ||
        !top_matrix_set(&mat, 0, 0, 4e307) ||
        !top_matrix_set(&mat, 1, 1, 4e307) ||
        !top_matrix_set(&mat, 2, 2, 4e307) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 6.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Only class zero contributes: weighted FPR = a*b/((1+b)*(1+a+b)).
     * At a=|b|=2e-162, the quotient rounds to the smallest subnormal. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2e-162) ||
        !top_matrix_set(&mat, 1, 0, 2e-162) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -2e-162) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        value != -nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr subnormal quotient boundary", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Smaller products have genuinely unrepresentable final magnitudes. */
    if (!top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 1, 0, 1e-200) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 1, 0, -1e-200) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr true final underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr numerator residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Supports [1, epsilon, -1, 2], rounded class rates [1, 1, 1, 0].
     * The weighted numerator must retain epsilon between cancelling terms.
     * This tests aggregation of rounded class rates, not exact real arithmetic. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, -4.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 0, 2, 3.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_set(&mat, 3, 0, 1.0) ||
        !top_matrix_set(&mat, 3, 3, 1.0) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 0.5) > 1e-12 ||
        !top_matrix_set(&mat, 1, 1, -1e-20) ||
        !top_matrix_confusion_weighted_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 + 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fpr signed numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 177: confusion_weighted_false_negative_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        fabs(value - (5.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_false_negative_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_false_negative_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class zero FNR overflows, but cancelling its nonzero row support
     * yields a finite aggregate. Exactly zero support must exclude that row. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr direct reduction and zero row", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* A tiny error rate must not be computed as one minus rounded recall. */
    if (!top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr tiny error retention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Off-diagonal contributions [1, epsilon, -1] retain epsilon;
     * all row supports are nonzero and their total rounds to three. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 2, 2.0) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, -1e-20) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 + 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr signed numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* A negative row support is not a zero row: its -1 still contributes. */
    if (!top_matrix_set(&mat, 2, 2, 0.0) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr negative support inclusion", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e307) ||
        !top_matrix_set(&mat, 0, 0, 4e307) ||
        !top_matrix_set(&mat, 1, 1, 4e307) ||
        !top_matrix_set(&mat, 2, 2, 4e307) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (2.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fnr row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 178: confusion_macro_false_negative_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-fnr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-fnr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_false_negative_rate(&mat, &value) ||
        fabs(value - (13.0 / 45.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fnr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_false_negative_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-fnr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_false_negative_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-fnr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Rates near [-1e308, -1e308, 0] have a representable mean. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_macro_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fnr finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* Rates near [-1e20, 1, 1e20] retain the middle score. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-20) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 1, -1e-20) ||
        !top_matrix_set(&mat, 2, 2, 1.0) ||
        !top_matrix_confusion_macro_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fnr signed average residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 179: confusion_macro_false_discovery_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-fdr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-fdr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_false_discovery_rate(&mat, &value) ||
        fabs(value - (31.0 / 105.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fdr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_false_discovery_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-fdr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_false_discovery_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-fdr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Rates near [-1e308, -1e308, 0] have a representable mean. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 1, 1e-308) ||
        !top_matrix_confusion_macro_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fdr finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* Rates near [-1e20, 1, 1e20] retain the middle score. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-20) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_set(&mat, 1, 2, -1e-20) ||
        !top_matrix_set(&mat, 2, 2, 1.0) ||
        !top_matrix_confusion_macro_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fdr signed average residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 180: confusion_weighted_false_discovery_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        fabs(value - (179.0 / 595.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_false_discovery_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_false_discovery_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class zero support is 2, with FDR near -1/epsilon. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 2, 0, -1e-308) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 2, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isinf(value) || value > 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e307) ||
        !top_matrix_set(&mat, 0, 0, 4e307) ||
        !top_matrix_set(&mat, 1, 1, 4e307) ||
        !top_matrix_set(&mat, 2, 2, 4e307) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (2.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Supports [a, 0, 0], with class-zero FDR b/(1+b). The weighted
     * quotient remains near b even when the intermediate product a*b is zero. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-200) ||
        !top_matrix_set(&mat, 1, 0, 1e-200) ||
        !top_matrix_set(&mat, 1, 1, -1e-200) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, -1e-200) ||
        !top_matrix_set(&mat, 1, 1, 1e-200) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr zero-rounded product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Nonzero subnormal products also need recomputation before division. */
    if (!top_matrix_set(&mat, 0, 2, 2e-162) ||
        !top_matrix_set(&mat, 1, 0, 2e-162) ||
        !top_matrix_set(&mat, 1, 1, -2e-162) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 0, -2e-162) ||
        !top_matrix_set(&mat, 1, 1, 2e-162) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr subnormal product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr numerator residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* The off-diagonal cycle has class FDRs [1, 1, 1]; the isolated
     * diagonal class has FDR zero. Supports [1, epsilon, -1, 2] leave
     * numerator epsilon and total support rounding to two. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-20) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 3, 3, 2.0) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 0.5) > 1e-12 ||
        !top_matrix_set(&mat, 1, 2, -1e-20) ||
        !top_matrix_confusion_weighted_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 + 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fdr signed numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 181: confusion_micro_negative_predictive_value
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-npv create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-npv setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_negative_predictive_value(&mat, &value) ||
        fabs(value - (29.0 / 34.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-npv", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_negative_predictive_value(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-npv data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_negative_predictive_value(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-npv object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_micro_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-npv large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-npv per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_negative_predictive_value(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_confusion_micro_negative_predictive_value(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-npv scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 2, 2) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 5.0) ||
        !top_matrix_set(&mat, 1, 1, 7.0) ||
        !top_matrix_confusion_micro_negative_predictive_value(&mat, &value) ||
        !isfinite(value) || fabs(value - 9.0 / 17.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-npv binary multiplicity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 1, 1) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_confusion_micro_negative_predictive_value(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-npv single-class convention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 182: confusion_micro_specificity
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-specificity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-specificity setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_specificity(&mat, &value) ||
        fabs(value - (29.0 / 34.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-specificity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_specificity(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-specificity data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_specificity(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-specificity object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_micro_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-specificity large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-specificity per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_specificity(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_confusion_micro_specificity(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-specificity scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 2, 2) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 5.0) ||
        !top_matrix_set(&mat, 1, 1, 7.0) ||
        !top_matrix_confusion_micro_specificity(&mat, &value) ||
        !isfinite(value) || fabs(value - 9.0 / 17.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-specificity asymmetric binary aggregation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 1, 1) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_confusion_micro_specificity(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-specificity single-class convention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 183: confusion_micro_false_positive_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-fpr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-fpr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_false_positive_rate(&mat, &value) ||
        fabs(value - (5.0 / 34.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fpr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_false_positive_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-fpr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_false_positive_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-fpr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 2.5e307) ||
        !top_matrix_set(&mat, 0, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_micro_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.25) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fpr large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fpr per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 2e-20) ||
        !top_matrix_confusion_micro_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fpr tiny-rate preservation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_false_positive_rate(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_confusion_micro_false_positive_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-fpr scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 2, 2) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 0, 5.0) ||
        !top_matrix_set(&mat, 1, 1, 7.0) ||
        !top_matrix_confusion_micro_false_positive_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 8.0 / 17.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fpr binary multiplicity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 1, 1) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_confusion_micro_false_positive_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-fpr single-class convention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 184: confusion_micro_balanced_accuracy
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_balanced_accuracy(&mat, &value) ||
        fabs(value - (53.0 / 68.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_balanced_accuracy(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_balanced_accuracy(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy count-overflow connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 2, 2) ||
        !top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-308) ||
        !top_matrix_confusion_micro_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy positive average overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_confusion_micro_balanced_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy negative average overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_confusion_micro_balanced_accuracy(&mat, &value) ||
        value != nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-micro-balanced-accuracy subnormal average", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 185: confusion_micro_false_negative_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-fnr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-fnr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_false_negative_rate(&mat, &value) ||
        fabs(value - (5.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fnr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_false_negative_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-fnr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_false_negative_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-fnr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 2.5e307) ||
        !top_matrix_set(&mat, 0, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_micro_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fnr large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fnr per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_confusion_micro_false_negative_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fnr tiny-rate preservation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_false_negative_rate(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_confusion_micro_false_negative_rate(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_confusion_micro_false_negative_rate(&mat, &value) ||
        value != 2.0) {
        ml_print_test_summary("top_matrix confusion-micro-fnr zero and signed total", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 1, 1) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_confusion_micro_false_negative_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-fnr single-class convention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 186: confusion_micro_false_discovery_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-fdr create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-fdr setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_false_discovery_rate(&mat, &value) ||
        fabs(value - (5.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fdr", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_false_discovery_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-fdr data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_false_discovery_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-fdr object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 2.5e307) ||
        !top_matrix_set(&mat, 0, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 5e307) ||
        !top_matrix_set(&mat, 2, 2, 5e307) ||
        !top_matrix_confusion_micro_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fdr large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fdr per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_confusion_micro_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fdr tiny-rate connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 0, 2, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 7.0) ||
        !top_matrix_confusion_micro_false_discovery_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 15.0 / 17.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fdr asymmetric aggregation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_false_discovery_rate(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_confusion_micro_false_discovery_rate(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_confusion_micro_false_discovery_rate(&mat, &value) ||
        value != 2.0) {
        ml_print_test_summary("top_matrix confusion-micro-fdr zero and signed total", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 187: confusion_matthews_corrcoef_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-mcc create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-mcc setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_matthews_corrcoef_for_class(&mat, 1, &value) ||
        fabs(value - (21.0 / sqrt(3960.0))) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_matthews_corrcoef_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-mcc data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_matthews_corrcoef_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-mcc object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 2) ||
        !top_matrix_set(&mat, 0, 0, 2e150) ||
        !top_matrix_set(&mat, 0, 1, 1e150) ||
        !top_matrix_set(&mat, 1, 0, 1e150) ||
        !top_matrix_set(&mat, 1, 1, 3e150) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - (5.0 / 12.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc scaled arithmetic", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* The remaining MCC cases exercise three classes, unlike the 2x2
     * scaled-arithmetic case above. */
    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 3, 3) ||
        !top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value) > 1e-12 ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value) > 1e-12 ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 2, &value) ||
        !isfinite(value) || fabs(value) > 1e-12 ||
        !top_matrix_confusion_macro_matthews_corrcoef(&mat, &value) ||
        !isfinite(value) || fabs(value) > 1e-12 ||
        !top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        !isfinite(value) || fabs(value) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc count-overflow independence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc count-overflow perfect correlation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_set(&mat, 0, 2, 1e308) ||
        !top_matrix_set(&mat, 1, 0, 1e308) ||
        !top_matrix_set(&mat, 2, 0, 1e308) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc count-overflow anticorrelation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc denominator underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 1, 1, 1e-200) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc numerator underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-200) ||
        !top_matrix_set(&mat, 1, 0, 1e-200) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc negative numerator underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12 ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc independent count scales", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-308) ||
        !top_matrix_set(&mat, 1, 0, 1e308) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-mcc independent anticorrelation scales", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 188: confusion_informedness_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-informedness create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-informedness setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_informedness_for_class(&mat, 1, &value) ||
        fabs(value - (7.0 / 22.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-informedness", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_informedness_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-informedness data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_informedness_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-informedness object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* One rate is tiny and the other is one; preserve either ordering. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_informedness_for_class(&mat, 0u, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_confusion_informedness_for_class(&mat, 1u, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-informedness tiny rate cancellation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_informedness_for_class(&mat, 0u, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_confusion_informedness_for_class(&mat, 1u, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        value != nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-informedness subnormal rate retention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, -1e-200) ||
        !top_matrix_confusion_informedness_for_class(&mat, 0u, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12 ||
        !top_matrix_confusion_informedness_for_class(&mat, 1u, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12 ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-informedness negative tiny rate retention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Opposite finite rates near +/-1e308 cancel before subtracting one. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_informedness_for_class(&mat, 0u, &value) ||
        value != -1.0 ||
        !top_matrix_confusion_informedness_for_class(&mat, 1u, &value) ||
        value != -1.0 ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-informedness opposite large rate cancellation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* At the smallest residual, the rates themselves become opposite infinities. */
    if (!top_matrix_set(&mat, 0, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_set(&mat, 1, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_informedness_for_class(&mat, 0u, &value) ||
        !isnan(value) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isnan(value)) {
        ml_print_test_summary("top_matrix confusion-informedness opposite infinity propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 189: confusion_markedness_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-markedness create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-markedness setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_markedness_for_class(&mat, 1, &value) ||
        fabs(value - 0.35) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-markedness", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_markedness_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-markedness data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_markedness_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-markedness object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Transposed informedness fixture: either precision or NPV is tiny,
     * while the other rate is one. Retain the tiny signed difference. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_markedness_for_class(&mat, 0u, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_confusion_markedness_for_class(&mat, 1u, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 0, -1e-200) ||
        !top_matrix_confusion_markedness_for_class(&mat, 0u, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12 ||
        !top_matrix_confusion_markedness_for_class(&mat, 1u, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-markedness tiny signed rate retention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_markedness_for_class(&mat, 0u, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_confusion_markedness_for_class(&mat, 1u, &value) ||
        value != nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-markedness subnormal rate retention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Opposite precision/NPV rates cancel before the final subtraction. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, -1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_set(&mat, 2, 1, 1e-308) ||
        !top_matrix_confusion_markedness_for_class(&mat, 0u, &value) ||
        value != -1.0 ||
        !top_matrix_confusion_markedness_for_class(&mat, 1u, &value) ||
        value != -1.0 ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-markedness opposite large rate cancellation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 2, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_set(&mat, 2, 1, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_markedness_for_class(&mat, 0u, &value) ||
        !isnan(value) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isnan(value)) {
        ml_print_test_summary("top_matrix confusion-markedness opposite infinity propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Same-sign finite rates can have a genuinely overflowing class sum. */
    if (!top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_set(&mat, 2, 1, 1e-308) ||
        !top_matrix_confusion_markedness_for_class(&mat, 0u, &value) ||
        !isinf(value) || value < 0.0) {
        ml_print_test_summary("top_matrix confusion-markedness overflowing finite rate sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 190: confusion_macro_matthews_corrcoef
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-mcc create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-mcc setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_matthews_corrcoef(&mat, &value) ||
        fabs(value - (((43.0 / sqrt(4620.0)) + (21.0 / sqrt(3960.0)) + (43.0 / 60.0)) / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-mcc", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_matthews_corrcoef(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-mcc data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_matthews_corrcoef(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-mcc object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-macro-mcc residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Rounded scores near [1, -1e-20/3, -0.5, -0.5] retain the small class. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 2, 3, 1.0) ||
        !top_matrix_set(&mat, 3, 2, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-20) ||
        !top_matrix_set(&mat, 2, 1, 1e-20) ||
        !top_matrix_confusion_macro_matthews_corrcoef(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-20 + 1.0 / 12.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-mcc average residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_macro_matthews_corrcoef(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-macro-mcc zero scale", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 191: confusion_weighted_matthews_corrcoef
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        fabs(value - (((6.0 * (43.0 / sqrt(4620.0))) +
                       (6.0 * (21.0 / sqrt(3960.0))) +
                       (5.0 * (43.0 / 60.0))) / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_matthews_corrcoef(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_matthews_corrcoef(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Signed diagonal entries give MCCs [-1, 0, -1]. A positive
     * total-support residual must survive cancellation even with numerator zero. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 6e307) ||
        !top_matrix_set(&mat, 1, 1, 6e307) ||
        !top_matrix_set(&mat, 2, 2, 6e307) ||
        !top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        !isfinite(value) || fabs(value) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc numerator residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Rounded MCCs [1, -epsilon/3, -0.5, -0.5], with supports
     * [1, epsilon, 1, 1], leave numerator -epsilon^2/3 and total three.
     * This checks aggregation of rounded scores, not exact real-valued MCC. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 2, 3, 1.0) ||
        !top_matrix_set(&mat, 3, 2, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-20) ||
        !top_matrix_set(&mat, 2, 1, 1e-20) ||
        !top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-40 + 1.0 / 9.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* In the same fixture, epsilon^2/9 enters the subnormal range.
     * Form the reference from a normal-sized coefficient before rescaling. */
    if (!top_matrix_set(&mat, 1, 2, scalbn(1.0, -530)) ||
        !top_matrix_set(&mat, 2, 1, scalbn(1.0, -530)) ||
        !top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        !isfinite(value) || value >= 0.0 ||
        fabs(value + scalbn(1.0 / 9.0, -1060)) > nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc subnormal numerator boundary", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 1, 2, 1e-200) ||
        !top_matrix_set(&mat, 2, 1, 1e-200) ||
        !top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc true final underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Finite signed entries, positive total support, but a negative product
     * of MCC marginals: undefined class correlations must propagate NaN. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_confusion_matthews_corrcoef_for_class(&mat, 0u, &value) ||
        !isnan(value) ||
        !top_matrix_confusion_weighted_matthews_corrcoef(&mat, &value) ||
        !isnan(value)) {
        ml_print_test_summary("top_matrix confusion-weighted-mcc undefined class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 192: confusion_macro_informedness
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-informedness create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-informedness setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_informedness(&mat, &value) ||
        fabs(value - (((43.0 / 66.0) + (7.0 / 22.0) + (43.0 / 60.0)) / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-informedness", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_informedness(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-informedness data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_informedness(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-informedness object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Each of the first two class scores fits near 1e308; their sum does not. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 2e-308) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 2e-308) ||
        !top_matrix_confusion_macro_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 2, -2e-308) ||
        !top_matrix_set(&mat, 1, 2, -2e-308) ||
        !top_matrix_confusion_macro_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-informedness signed finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* With zero denominators, each class is 0 + 0 - 1, not zero. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_macro_informedness(&mat, &value) ||
        value != -1.0) {
        ml_print_test_summary("top_matrix confusion-macro-informedness zero matrix convention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 193: confusion_weighted_informedness
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_informedness(&mat, &value) ||
        fabs(value - (((6.0 * (43.0 / 66.0)) +
                       (6.0 * (7.0 / 22.0)) +
                       (5.0 * (43.0 / 60.0))) / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_informedness(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_informedness(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class informedness [1, 0, 1], with a positive total-support residual. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_informedness(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_informedness(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class zero support 2 multiplies finite informedness near 1/epsilon.
     * The raw product overflows, but division by total support is finite. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 2, -1e-308) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 1, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isinf(value) || value < 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 6e307) ||
        !top_matrix_set(&mat, 1, 1, 6e307) ||
        !top_matrix_set(&mat, 2, 2, 6e307) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* All class scores are one. Each tiny class has the other's residual
     * outside its row, avoiding the three-class zero-denominator convention.
     * Numerator and total support both retain 2*epsilon between +1 and -1. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, 1e-20) ||
        !top_matrix_set(&mat, 3, 3, -1.0) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness numerator and support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Supports [a, 1, 0, 0], scores [b, 0, 0, 0]: the only
     * weighted contribution is a*b, with total support rounding to one. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2e-162) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 2, 0, -2e-162) ||
        !top_matrix_set(&mat, 2, 2, 2e-162) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 2e-162) ||
        !top_matrix_set(&mat, 2, 2, -2e-162) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        value != -nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness subnormal product boundary", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 2, 0, -1e-200) ||
        !top_matrix_set(&mat, 2, 2, 1e-200) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 2, 0, 1e-200) ||
        !top_matrix_set(&mat, 2, 2, -1e-200) ||
        !top_matrix_confusion_weighted_informedness(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-informedness true final underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 194: confusion_macro_markedness
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-markedness create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-markedness setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_markedness(&mat, &value) ||
        fabs(value - (((43.0 / 70.0) + (7.0 / 20.0) + (43.0 / 60.0)) / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-markedness", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_markedness(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-markedness data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_markedness(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-markedness object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Each of the first two class scores fits near 1e308; their sum does not. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 0, 2e-308) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 1, 2e-308) ||
        !top_matrix_confusion_macro_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 2.0 / 3.0) > 1e-12 ||
        !top_matrix_set(&mat, 2, 0, -2e-308) ||
        !top_matrix_set(&mat, 2, 1, -2e-308) ||
        !top_matrix_confusion_macro_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-markedness signed finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* With zero denominators, each class is 0 + 0 - 1, not zero. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_macro_markedness(&mat, &value) ||
        value != -1.0) {
        ml_print_test_summary("top_matrix confusion-macro-markedness zero matrix convention", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 195: confusion_weighted_markedness
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_markedness(&mat, &value) ||
        fabs(value - (((6.0 * (43.0 / 70.0)) +
                       (6.0 * (7.0 / 20.0)) +
                       (5.0 * (43.0 / 60.0))) / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_markedness(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_markedness(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class markedness [1, 0, 1] gives numerator zero with positive support. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_markedness(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_markedness(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Support 2 times class-zero markedness near -1/epsilon overflows,
     * although dividing the weighted sum by total support is finite. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 2, 1e-308) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 2, -1e-308) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 1, 2, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isinf(value) || value > 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 6e307) ||
        !top_matrix_set(&mat, 1, 1, 6e307) ||
        !top_matrix_set(&mat, 2, 2, 6e307) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Positive case: supports [a, b, 0] with a=b. Classes zero and one
     * both have markedness near b, so products underflow before division.
     * Negative case: supports [2a, -a, 0] and scores near [-a, -a, -1]. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-200) ||
        !top_matrix_set(&mat, 1, 1, 1e-200) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 2, 2e-200) ||
        !top_matrix_set(&mat, 1, 1, -1e-200) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness zero-rounded product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 2, 2e-162) ||
        !top_matrix_set(&mat, 1, 1, 2e-162) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 2, 4e-162) ||
        !top_matrix_set(&mat, 1, 1, -2e-162) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness subnormal product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Each class score is one; numerator and support both retain 2e-20. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, 1e-20) ||
        !top_matrix_set(&mat, 3, 3, -1.0) ||
        !top_matrix_confusion_weighted_markedness(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-markedness numerator and support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 196: confusion_micro_informedness
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-informedness create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-informedness setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_informedness(&mat, &value) ||
        fabs(value - (19.0 / 34.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-informedness", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_informedness(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-informedness data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_informedness(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-informedness object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 197: confusion_micro_markedness
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-markedness create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-markedness setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_markedness(&mat, &value) ||
        fabs(value - (19.0 / 34.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-markedness", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_markedness(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-markedness data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_markedness(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-markedness object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 198: confusion_expected_accuracy
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-expected-accuracy create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-expected-accuracy setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_expected_accuracy(&mat, &value) ||
        fabs(value - (97.0 / 289.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-expected-accuracy", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_expected_accuracy(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-expected-accuracy data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_expected_accuracy(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-expected-accuracy object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 3) ||
        !top_matrix_set(&mat, 0, 0, 5e200) ||
        !top_matrix_set(&mat, 0, 1, 1e200) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2e200) ||
        !top_matrix_set(&mat, 1, 1, 3e200) ||
        !top_matrix_set(&mat, 1, 2, 1e200) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1e200) ||
        !top_matrix_set(&mat, 2, 2, 4e200) ||
        !top_matrix_confusion_expected_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value - (97.0 / 289.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-expected-accuracy scaled arithmetic", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 6e307) ||
        !top_matrix_confusion_expected_accuracy(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-expected-accuracy large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 199: confusion_cohens_kappa
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-kappa create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-kappa setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_cohens_kappa(&mat, &value) ||
        fabs(value - (107.0 / 192.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-kappa", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_cohens_kappa(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-kappa data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_cohens_kappa(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-kappa object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 6e307) ||
        !top_matrix_confusion_cohens_kappa(&mat, &value) ||
        !isfinite(value) || fabs(value) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-kappa large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 200: confusion_jaccard_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-jaccard create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-jaccard setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_jaccard_for_class(&mat, 1, &value) ||
        fabs(value - (3.0 / 8.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-jaccard", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_jaccard_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-jaccard data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_jaccard_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-jaccard object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 2, 2) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 5e307) ||
        !top_matrix_set(&mat, 1, 0, 5e307) ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        !top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-jaccard scaled arithmetic", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 3, 3) ||
        !top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12 ||
        !top_matrix_confusion_jaccard_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12 ||
        !top_matrix_confusion_jaccard_for_class(&mat, 2, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12 ||
        !top_matrix_confusion_macro_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12 ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-jaccard count-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e-308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-jaccard unused-region scale isolation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_confusion_jaccard_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-jaccard scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 201: confusion_macro_jaccard
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-jaccard create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-jaccard setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_jaccard(&mat, &value) ||
        fabs(value - ((5.0 / 8.0 + 3.0 / 8.0 + 2.0 / 3.0) / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-jaccard", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_jaccard(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-jaccard data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_jaccard(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-jaccard object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 5, 5)) {
        ml_print_test_summary("top_matrix confusion-macro-jaccard range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Scores near [1e308, 1e308, 0, 0, 0] have a finite mean. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 1, 3, 1e-308) ||
        !top_matrix_confusion_macro_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 0.4) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-jaccard finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* Scores near [1e20, 1, 0, 0, -1e20] retain the isolated class. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 4, 4, 1.0) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_set(&mat, 0, 3, 1e-20) ||
        !top_matrix_set(&mat, 4, 2, -1.0) ||
        !top_matrix_set(&mat, 4, 3, -1e-20) ||
        !top_matrix_confusion_macro_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-jaccard signed average residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 202: confusion_weighted_jaccard
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        fabs(value - ((6.0 * (5.0 / 8.0) +
                       6.0 * (3.0 / 8.0) +
                       5.0 * (2.0 / 3.0)) / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_jaccard(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_jaccard(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* All diagonal-only class Jaccards are one; retain positive support. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Product-range regression for weighted Jaccard.
     */
    if (!top_matrix_create(&mat, 9, 9)) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard product-range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Class zero has support 4 and Jaccard 2/epsilon. Four cancelling
     * false-positive entries keep its union at epsilon. Four isolated
     * diagonals make total support 8+epsilon, leaving a finite quotient.
     * epsilon=2e-308 keeps the class score finite (1e308), while its
     * normalized support of 2 still makes the weighted product overflow. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 2.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 3, 0, -1.0) ||
        !top_matrix_set(&mat, 4, 0, -1.0) ||
        !top_matrix_set(&mat, 5, 5, 2.0) ||
        !top_matrix_set(&mat, 6, 6, 2.0) ||
        !top_matrix_set(&mat, 7, 7, 2.0) ||
        !top_matrix_set(&mat, 8, 8, 2.0) ||
        !top_matrix_set(&mat, 8, 0, 2e-308) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value / 5e307 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 8, 0, -2e-308) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value / 5e307 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 8, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        !isinf(value) || value < 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard underflow create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Row-zero support is a; its Jaccard is b/(1+a). Other class scores
     * are zero and total support rounds to one, isolating product a*b. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2e-162) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_set(&mat, 0, 0, -2e-162) ||
        !top_matrix_set(&mat, 0, 1, 4e-162) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        value != -nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard subnormal product boundary", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, -1e-200) ||
        !top_matrix_set(&mat, 0, 1, 2e-200) ||
        !top_matrix_confusion_weighted_jaccard(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-jaccard true final underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 203: confusion_fowlkes_mallows_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-fm create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-fm setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_fowlkes_mallows_for_class(&mat, 1, &value) ||
        fabs(value - sqrt(0.3)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fm", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_fowlkes_mallows_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-fm data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_fowlkes_mallows_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-fm object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-300) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_confusion_fowlkes_mallows_for_class(&mat, 0, &value) ||
        !isfinite(value) || value == 0.0 ||
        fabs((value / 1e-300) - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fm tiny-metric stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e308) ||
        !top_matrix_confusion_fowlkes_mallows_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-144 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fm unequal-magnitude precision", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_confusion_fowlkes_mallows_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-144 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-fm unequal-magnitude recall", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 1, 0, -1e-20) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_confusion_fowlkes_mallows_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-144 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 1, 1e308) ||
        !top_matrix_confusion_fowlkes_mallows_for_class(&mat, 0, &value) ||
        !isnan(value)) {
        ml_print_test_summary("top_matrix confusion-fm signed product", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 204: confusion_macro_fowlkes_mallows
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-fm create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-fm setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_fowlkes_mallows(&mat, &value) ||
    fabs(value - ((sqrt(25.0 / 42.0) + sqrt(0.3) + sqrt(16.0 / 25.0)) / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fm", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_fowlkes_mallows(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-fm data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_fowlkes_mallows(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-fm object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-macro-fm range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Symmetric rows/columns give FM scores near [1e308, 1e308, 0, 0]. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 2, 0, 1e-308) ||
        !top_matrix_set(&mat, 1, 3, 1e-308) ||
        !top_matrix_set(&mat, 3, 1, 1e-308) ||
        !top_matrix_confusion_macro_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 0.5) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-fm finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_macro_fowlkes_mallows(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_confusion_macro_fowlkes_mallows(&mat, &value) ||
        !isnan(value)) {
        ml_print_test_summary("top_matrix confusion-macro-fm zero and undefined class", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 205: confusion_weighted_fowlkes_mallows
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-fm create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-fm setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_fowlkes_mallows(&mat, &value) ||
    fabs(value - ((6.0 * sqrt(25.0 / 42.0) +
                   6.0 * sqrt(0.3) +
                   5.0 * sqrt(16.0 / 25.0)) / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fm", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
                   }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_fowlkes_mallows(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fm data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_fowlkes_mallows(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-fm object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Diagonal class scores are one; retain the positive support residual. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fm support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_fowlkes_mallows(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_fowlkes_mallows(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-fm nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fm large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fm row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Class zero has support a, precision a/(1+a), recall one and
     * FM sqrt(a/(1+a)); the other row has exactly zero support and FM zero.
     * The weighted product can underflow although the final quotient is normal. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2e-216) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -1.0) ||
        !top_matrix_confusion_weighted_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value / sqrt(2e-216) - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fm subnormal product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) ||
        fabs(value / sqrt(nextafter(0.0, 1.0)) - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-fm zero-rounded product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 206: confusion_micro_jaccard
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_jaccard(&mat, &value) ||
        fabs(value - (6.0 / 11.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_jaccard(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_jaccard(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_micro_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 0, 2, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 7.0) ||
        !top_matrix_confusion_micro_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 16.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard asymmetric multiplicity", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2e-300) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_confusion_micro_jaccard(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-300 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard tiny ratio", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_jaccard(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -5e307) ||
        !top_matrix_confusion_micro_jaccard(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-micro-jaccard scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 207: confusion_micro_fowlkes_mallows
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-fm create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-fm setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_fowlkes_mallows(&mat, &value) ||
        fabs(value - (12.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fm", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_fowlkes_mallows(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-fm data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_fowlkes_mallows(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-fm object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_micro_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fm large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-300) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_confusion_micro_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || value == 0.0 ||
        fabs((value / 1e-300) - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fm tiny-metric stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fm dense-overflow connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 0, 2, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 7.0) ||
        !top_matrix_confusion_micro_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 17.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fm asymmetric aggregation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_confusion_micro_fowlkes_mallows(&mat, &value) ||
        value != 1.0 ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_confusion_micro_fowlkes_mallows(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 1, 1, 1e-308) ||
        !top_matrix_confusion_micro_fowlkes_mallows(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-fm signed zero and large ratio", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 208: confusion_dice_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-dice create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-dice setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_dice_for_class(&mat, 1, &value) ||
        fabs(value - (6.0 / 11.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-dice", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_dice_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-dice data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_dice_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-dice object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, 5e307) ||
        !top_matrix_set(&mat, 1, 0, 5e307) ||
        !top_matrix_confusion_dice_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - (2.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-dice large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_dice_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_dice_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_dice_for_class(&mat, 2, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_macro_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-dice count-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e-308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_confusion_dice_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-dice unused-region scale isolation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_dice_for_class(&mat, 0, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 0, 1, -1e308) ||
        !top_matrix_set(&mat, 1, 0, -1e308) ||
        !top_matrix_confusion_dice_for_class(&mat, 0, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-dice scaled zero denominator", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 209: confusion_macro_dice
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-dice create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-dice setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_dice(&mat, &value) ||
        fabs(value - ((10.0 / 13.0 + 6.0 / 11.0 + 4.0 / 5.0) / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-dice", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_dice(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-dice data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_dice(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-dice object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    if (!top_matrix_create(&mat, 5, 5)) {
        ml_print_test_summary("top_matrix confusion-macro-dice range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Scores near [1e308, 1e308, 0, 0, 0] have a finite mean. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 1, 1, 0.5) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_set(&mat, 0, 2, 1e-308) ||
        !top_matrix_set(&mat, 1, 3, 1e-308) ||
        !top_matrix_confusion_macro_dice(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 0.4) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-dice finite overflowing sum", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* Scores near [1e20, 1, 0, 0, -1e20] retain the isolated class. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 0.5) ||
        !top_matrix_set(&mat, 1, 1, 0.5) ||
        !top_matrix_set(&mat, 4, 4, 0.5) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_set(&mat, 0, 3, 1e-20) ||
        !top_matrix_set(&mat, 4, 2, -1.0) ||
        !top_matrix_set(&mat, 4, 3, -1e-20) ||
        !top_matrix_confusion_macro_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - 0.2) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-dice signed average residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 210: confusion_weighted_dice
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-dice create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-dice setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_dice(&mat, &value) ||
        fabs(value - ((6.0 * (10.0 / 13.0) +
                       6.0 * (6.0 / 11.0) +
                       5.0 * (4.0 / 5.0)) / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-dice", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_dice(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-dice data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_dice(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-dice object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Diagonal Dice scores are one; numerator and support retain epsilon. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-dice support and numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_dice(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_weighted_dice(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-dice nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-dice large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-dice row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 9, 9)) {
        ml_print_test_summary("top_matrix confusion-weighted-dice product-range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Class zero has support 2 and Dice 2/epsilon. Three cancelling FP
     * entries leave its denominator at epsilon; five isolated unit diagonals
     * make total support 4+epsilon. epsilon=2e-308 keeps Dice finite at
     * 1e308 while the weighted product overflows; the quotient is 5e307. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 3, 0, -1.0) ||
        !top_matrix_set(&mat, 4, 4, 1.0) ||
        !top_matrix_set(&mat, 5, 5, 1.0) ||
        !top_matrix_set(&mat, 6, 6, 1.0) ||
        !top_matrix_set(&mat, 7, 7, 1.0) ||
        !top_matrix_set(&mat, 8, 8, 1.0) ||
        !top_matrix_set(&mat, 8, 0, 2e-308) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value / 5e307 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 8, 0, -2e-308) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value / 5e307 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-dice overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 8, 0, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isinf(value) || value < 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-dice nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-dice underflow create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Class zero has support a and Dice near b; the other nonempty row
     * has exactly zero support. Division by total support a recovers b. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-162) ||
        !top_matrix_set(&mat, 0, 1, 1e-162) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, -1.0) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 0, -1e-162) ||
        !top_matrix_set(&mat, 0, 1, 3e-162) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e-162 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-dice subnormal product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, 5e-201) ||
        !top_matrix_set(&mat, 0, 1, 5e-201) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 0, 0, -5e-201) ||
        !top_matrix_set(&mat, 0, 1, 15e-201) ||
        !top_matrix_confusion_weighted_dice(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-200 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-dice zero-rounded product recovery", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 211: confusion_micro_dice
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-dice create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-dice setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_dice(&mat, &value) ||
        fabs(value - (12.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-dice", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_dice(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-dice data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_dice(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-dice object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_micro_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-dice large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_micro_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-dice per-class count overflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2.0) ||
        !top_matrix_set(&mat, 0, 1, 3.0) ||
        !top_matrix_set(&mat, 0, 2, 5.0) ||
        !top_matrix_set(&mat, 1, 2, 7.0) ||
        !top_matrix_confusion_micro_dice(&mat, &value) ||
        !isfinite(value) || fabs(value - 2.0 / 17.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-dice asymmetric aggregation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e-300) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_confusion_micro_dice(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e-300 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-dice tiny-ratio connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_confusion_micro_dice(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -1.0) ||
        !top_matrix_confusion_micro_dice(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_confusion_micro_dice(&mat, &value) ||
        value != -1.0) {
        ml_print_test_summary("top_matrix confusion-micro-dice zero and signed ratio", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 212: confusion_prevalence_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-prevalence create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-prevalence setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_prevalence_for_class(&mat, 1, &value) ||
        fabs(value - (6.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-prevalence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_prevalence_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-prevalence data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_prevalence_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-prevalence object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Retain the positive total hidden between cancelling unit entries. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_confusion_prevalence_for_class(&mat, 0, &value) ||
        value != 1.0 ||
        !top_matrix_confusion_macro_prevalence(&mat, &value) ||
        fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-prevalence positive residual and macro connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* The selected-row numerator needs its own compensation as well. */
    if (!top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_prevalence_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-prevalence numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, 0.0) ||
        !top_matrix_set(&mat, 0, 1, -1e-20) ||
        top_matrix_confusion_prevalence_for_class(&mat, 0, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        top_matrix_confusion_prevalence_for_class(&mat, 0, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-prevalence nonpositive residual rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_prevalence_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-prevalence large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 213: confusion_detection_rate_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-detection-rate create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-detection-rate setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_detection_rate_for_class(&mat, 1, &value) ||
        fabs(value - (3.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-detection-rate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_detection_rate_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-detection-rate data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_detection_rate_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-detection-rate object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1e-20) ||
        !top_matrix_set(&mat, 0, 2, -1.0) ||
        !top_matrix_confusion_detection_rate_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0) > 1e-12 ||
        !top_matrix_confusion_macro_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e20 - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-detection-rate positive residual and macro connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 0, 1, -1e-20) ||
        top_matrix_confusion_detection_rate_for_class(&mat, 0, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        top_matrix_confusion_detection_rate_for_class(&mat, 0, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-detection-rate nonpositive residual rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_detection_rate_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-detection-rate large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 214: confusion_detection_prevalence_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_detection_prevalence_for_class(&mat, 1, &value) ||
        fabs(value - (5.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_detection_prevalence_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_detection_prevalence_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Retain the positive total hidden between cancelling unit entries. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 0, 1e-20) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_confusion_detection_prevalence_for_class(&mat, 0, &value) ||
        value != 1.0 ||
        !top_matrix_confusion_macro_detection_prevalence(&mat, &value) ||
        fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence positive residual and macro connection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* The selected-column numerator needs its own compensation as well. */
    if (!top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_confusion_detection_prevalence_for_class(&mat, 0, &value) ||
        !isfinite(value) || fabs(value / 1e-20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence numerator residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 0, -1e-20) ||
        top_matrix_confusion_detection_prevalence_for_class(&mat, 0, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 0, 0.0) ||
        top_matrix_confusion_detection_prevalence_for_class(&mat, 0, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence nonpositive residual rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_detection_prevalence_for_class(&mat, 1, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-detection-prevalence large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

        /*
     * Test 215: confusion_macro_prevalence
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-prevalence create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-prevalence setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_prevalence(&mat, &value) ||
        fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-prevalence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_prevalence(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-prevalence data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_prevalence(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-prevalence object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Summing rounded class ratios loses their exact partition identity. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_macro_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 1, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_macro_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-prevalence partition identity and overflowing ratios", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_macro_prevalence(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_macro_prevalence(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_fill(&mat, 0.0) ||
        top_matrix_confusion_macro_prevalence(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-macro-prevalence nonpositive total rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_macro_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-prevalence large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 216: confusion_macro_detection_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_detection_rate(&mat, &value) ||
        fabs(value - (4.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_detection_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_detection_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* trace/total overflows, but dividing by three yields a finite mean. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, -2.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 1e-308) ||
        !top_matrix_confusion_macro_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 2.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate finite aggregate range", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    /* Cancel diagonal terms before forming individually overflowing ratios. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, nextafter(0.0, 1.0)) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_macro_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate cancelling overflowing ratios", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_macro_detection_rate(&mat, &value) || value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_macro_detection_rate(&mat, &value) || value != 123.0) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate nonpositive total rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_macro_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-detection-rate large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 217: confusion_macro_detection_prevalence
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-macro-detection-prevalence create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-macro-detection-prevalence setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_macro_detection_prevalence(&mat, &value) ||
        fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-detection-prevalence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_macro_detection_prevalence(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-macro-detection-prevalence data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_macro_detection_prevalence(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-macro-detection-prevalence object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    /* Summing rounded class ratios loses their exact partition identity. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_macro_detection_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12 ||
        !top_matrix_set(&mat, 1, 1, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_macro_detection_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - 1.0 / 3.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-detection-prevalence partition identity and overflowing ratios", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_macro_detection_prevalence(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        top_matrix_confusion_macro_detection_prevalence(&mat, &value) ||
        value != 123.0 ||
        !top_matrix_fill(&mat, 0.0) ||
        top_matrix_confusion_macro_detection_prevalence(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-macro-detection-prevalence nonpositive total rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_macro_detection_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-macro-detection-prevalence large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 218: confusion_weighted_detection_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        fabs(value - (68.0 / 289.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_detection_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_detection_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 9.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 4, 4)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate product-range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Total support is epsilon. The first three support*rate terms overflow
     * or cancel at approximately 2e308, -1e308, -1e308; the epsilon-support
     * fourth row leaves a finite signed quotient near 1e308. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 0, -1.0) ||
        !top_matrix_set(&mat, 1, 1, 1.0) ||
        !top_matrix_set(&mat, 1, 2, -1.0) ||
        !top_matrix_set(&mat, 2, 0, -1.0) ||
        !top_matrix_set(&mat, 2, 1, -1.0) ||
        !top_matrix_set(&mat, 2, 2, 1.0) ||
        !top_matrix_set(&mat, 3, 0, -1.0) ||
        !top_matrix_set(&mat, 3, 1, 1e-308) ||
        !top_matrix_set(&mat, 3, 3, 1.0) ||
        !top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 - 1.0) > 1e-12 ||
        !top_matrix_set(&mat, 3, 0, 1.0) ||
        !top_matrix_set(&mat, 3, 3, -1.0) ||
        !top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value / 1e308 + 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate overflowing product finite quotient", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate underflow create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Class zero has support a and detection rate approximately b; class one
     * supplies the unit total with a zero diagonal. This isolates a*b. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2e-162) ||
        !top_matrix_set(&mat, 1, 0, 1.0) ||
        !top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_set(&mat, 0, 0, -2e-162) ||
        !top_matrix_set(&mat, 0, 1, 4e-162) ||
        !top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        value != -nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate subnormal product boundary", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, -1e-200) ||
        !top_matrix_set(&mat, 0, 1, 2e-200) ||
        !top_matrix_confusion_weighted_detection_rate(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-rate true final underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 219: confusion_weighted_detection_prevalence
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_detection_prevalence(&mat, &value) ||
        fabs(value - (97.0 / 289.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_detection_prevalence(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_detection_prevalence(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_detection_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_detection_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence cancellation create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Row supports are 1, epsilon, -1 while column totals are 1,
     * epsilon-2, 1. Independent compensation retains the finite -1
     * weighted residual and the epsilon total support. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 1, -2.0) ||
        !top_matrix_set(&mat, 2, 2, 1.0) ||
        !top_matrix_confusion_weighted_detection_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value / -2e20 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence cancellation residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence underflow create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Class zero has row support a and column prevalence approximately b.
     * Column one cancels exactly; the unit column has zero row support. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 2e-162) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_confusion_weighted_detection_prevalence(&mat, &value) ||
        value != nextafter(0.0, 1.0) ||
        !top_matrix_set(&mat, 0, 0, -2e-162) ||
        !top_matrix_set(&mat, 0, 1, 4e-162) ||
        !top_matrix_set(&mat, 1, 1, -4e-162) ||
        !top_matrix_confusion_weighted_detection_prevalence(&mat, &value) ||
        value != -nextafter(0.0, 1.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence subnormal product boundary", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 0, 0, 1e-200) ||
        !top_matrix_set(&mat, 0, 1, 0.0) ||
        !top_matrix_set(&mat, 1, 1, 0.0) ||
        !top_matrix_confusion_weighted_detection_prevalence(&mat, &value) ||
        value != 0.0 ||
        !top_matrix_set(&mat, 0, 0, -1e-200) ||
        !top_matrix_set(&mat, 0, 1, 2e-200) ||
        !top_matrix_set(&mat, 1, 1, -2e-200) ||
        !top_matrix_confusion_weighted_detection_prevalence(&mat, &value) ||
        value != 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-detection-prevalence true final underflow", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 220: confusion_weighted_prevalence
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_weighted_prevalence(&mat, &value) ||
        fabs(value - (97.0 / 289.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_weighted_prevalence(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_weighted_prevalence(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_weighted_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence large-support stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 1e308) ||
        !top_matrix_confusion_weighted_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence row-overflow stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence support-residual create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    /* Diagonal row supports 1, epsilon, -1 leave total support epsilon.
     * Their squared weighted contribution remains finite before division. */
    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1.0) ||
        !top_matrix_set(&mat, 1, 1, 1e-20) ||
        !top_matrix_set(&mat, 2, 2, -1.0) ||
        !top_matrix_confusion_weighted_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value / 2e40 - 1.0) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence positive support residual", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    value = 123.0;
    if (!top_matrix_set(&mat, 1, 1, -1e-20) ||
        top_matrix_confusion_weighted_prevalence(&mat, &value) ||
        value != 123.0) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence nonpositive support rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    if (!top_matrix_set(&mat, 1, 1, nextafter(0.0, 1.0)) ||
        !top_matrix_confusion_weighted_prevalence(&mat, &value) ||
        !isinf(value) || value < 0.0) {
        ml_print_test_summary("top_matrix confusion-weighted-prevalence nonfinite class propagation", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }
    top_matrix_destroy(&mat);

    /*
     * Test 221: confusion_micro_prevalence
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-prevalence create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-prevalence setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_prevalence(&mat, &value) ||
        fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-prevalence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_prevalence(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-prevalence data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_prevalence(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-prevalence object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_micro_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-prevalence large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 222: confusion_micro_detection_rate
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-detection-rate create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-detection-rate setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_detection_rate(&mat, &value) ||
        fabs(value - (4.0 / 17.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-detection-rate", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_detection_rate(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-detection-rate data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_detection_rate(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-detection-rate object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_micro_detection_rate(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-detection-rate large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 223: confusion_micro_detection_prevalence
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-micro-detection-prevalence create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-micro-detection-prevalence setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_micro_detection_prevalence(&mat, &value) ||
        fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-detection-prevalence", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_micro_detection_prevalence(&mat, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-micro-detection-prevalence data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_micro_detection_prevalence(&mat, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-micro-detection-prevalence object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_fill(&mat, 0.0) ||
        !top_matrix_set(&mat, 0, 0, 1e308) ||
        !top_matrix_set(&mat, 1, 1, 1e308) ||
        !top_matrix_set(&mat, 2, 2, 1e308) ||
        !top_matrix_confusion_micro_detection_prevalence(&mat, &value) ||
        !isfinite(value) || fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-micro-detection-prevalence large-count stability", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);

    /*
     * Test 224: confusion_lift_for_class
     */
    if (!top_matrix_create(&mat, 3, 3)) {
        ml_print_test_summary("top_matrix confusion-lift create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_set(&mat, 0, 0, 5.0) ||
        !top_matrix_set(&mat, 0, 1, 1.0) ||
        !top_matrix_set(&mat, 0, 2, 0.0) ||
        !top_matrix_set(&mat, 1, 0, 2.0) ||
        !top_matrix_set(&mat, 1, 1, 3.0) ||
        !top_matrix_set(&mat, 1, 2, 1.0) ||
        !top_matrix_set(&mat, 2, 0, 0.0) ||
        !top_matrix_set(&mat, 2, 1, 1.0) ||
        !top_matrix_set(&mat, 2, 2, 4.0)) {
        ml_print_test_summary("top_matrix confusion-lift setup", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (!top_matrix_confusion_lift_for_class(&mat, 1, &value) ||
        fabs(value - (17.0 / 10.0)) > 1e-12) {
        ml_print_test_summary("top_matrix confusion-lift", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    original_data = mat.data;
    if (top_matrix_confusion_lift_for_class(&mat, 1, &mat.data[4]) ||
        !top_matrix_is_valid(&mat) || mat.data != original_data ||
        mat.data[0] != 5.0 || mat.data[4] != 3.0 || mat.data[8] != 4.0) {
        ml_print_test_summary("top_matrix confusion-lift data-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    if (top_matrix_confusion_lift_for_class(&mat, 1, (double*)&mat) ||
        !top_matrix_is_valid(&mat) || mat.rows != 3u || mat.cols != 3u ||
        mat.data != original_data) {
        ml_print_test_summary("top_matrix confusion-lift object-output rejection", ML_STATUS_ERROR);
        top_matrix_destroy(&mat);
        return ML_STATUS_ERROR;
    }

    top_matrix_destroy(&mat);
    
    ml_print_test_summary("top_matrix tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
