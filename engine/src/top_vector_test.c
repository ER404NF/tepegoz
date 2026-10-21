#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "top_vector_test.h"
#include "top_vector.h"
#include "ml_console.h"

ml_status top_run_vector_tests(void) {
    top_vector vec;
    top_vector src;
    top_vector dst;
    size_t i;
    size_t index;
    size_t count_value;
    double value;
    double* original_data;
    double* original_src_data;
    double* original_dst_data;

    ml_print_separator();
    printf("Running top_vector tests...\n");
    ml_print_separator();

    /*
     * Test 1: deterministic empty state
     */
    top_vector_set_empty(&vec);
    if (vec.length != 0 || vec.data != NULL || !top_vector_is_valid(&vec)) {
        ml_print_test_summary("top_vector empty-state contract", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    vec.length = 1u;
    vec.data = (double*)&vec;
    if (top_vector_is_valid(&vec)) {
        ml_print_test_summary("top_vector validity rejects self-owned metadata", ML_STATUS_ERROR);
        top_vector_set_empty(&vec);
        return ML_STATUS_ERROR;
    }
    top_vector_set_empty(&vec);

    if (top_vector_create(&vec, SIZE_MAX / sizeof(double) + 1u) ||
        vec.length != 0u || vec.data != NULL || !top_vector_is_valid(&vec)) {
        ml_print_test_summary("top_vector create rejects byte overflow", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 2: create
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (vec.length != 4 || vec.data == NULL || !top_vector_is_valid(&vec)) {
        ml_print_test_summary("top_vector post-create validity", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.length = SIZE_MAX / sizeof(double) + 1u;
    if (top_vector_is_valid(&vec)) {
        ml_print_test_summary("top_vector validity rejects byte overflow", ML_STATUS_ERROR);
        vec.length = 4u;
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }
    vec.length = 4u;

    original_data = vec.data;
    if (top_vector_resize(&vec, SIZE_MAX / sizeof(double) + 1u) ||
        vec.length != 4u || vec.data != original_data || !top_vector_is_valid(&vec)) {
        ml_print_test_summary("top_vector resize rejects byte overflow transactionally", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 3: fill
     */
    if (!top_vector_fill(&vec, 3.5)) {
        ml_print_test_summary("top_vector fill", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < vec.length; ++i) {
        if (!top_vector_get(&vec, i, &value) || value != 3.5) {
            ml_print_test_summary("top_vector fill verification", ML_STATUS_ERROR);
            top_vector_destroy(&vec);
            return ML_STATUS_ERROR;
        }
    }

    /*
     * Test 4: set
     */
    if (!top_vector_set(&vec, 2, 9.0)) {
        ml_print_test_summary("top_vector set", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 9.0) {
        ml_print_test_summary("top_vector set verification", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_get(&vec, 2, &vec.data[0]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 3.5 || vec.data[1] != 3.5 ||
        vec.data[2] != 9.0 || vec.data[3] != 3.5) {
        ml_print_test_summary("top_vector get data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_get(&vec, 2, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector get object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_set(&vec, 10, 1.0)) {
        ml_print_test_summary("top_vector out-of-range set rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    value = 123.0;
    if (top_vector_get(&vec, 10, &value) || value != 123.0) {
        ml_print_test_summary("top_vector out-of-range get rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 5: same-shape helper success case
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector same-shape src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector same-shape dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_same_shape(&src, &dst)) {
        ml_print_test_summary("top_vector same-shape success", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 6: copy
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fill(&src, 2.25)) {
        ml_print_test_summary("top_vector src fill", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_copy(&dst, &src)) {
        ml_print_test_summary("top_vector copy", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_equal(&src, &dst)) {
        ml_print_test_summary("top_vector copy equality", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 7: equal helper success and rejection
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector equal src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector equal dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 1.0) ||
        !top_vector_set(&dst, 1, 2.0) ||
        !top_vector_set(&dst, 2, 3.0)) {
        ml_print_test_summary("top_vector equal setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_equal(&src, &dst)) {
        ml_print_test_summary("top_vector equal success", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&dst, 2, 99.0)) {
        ml_print_test_summary("top_vector equal rejection setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_equal(&src, &dst)) {
        ml_print_test_summary("top_vector equal value rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 8: clone creates independent owned copy
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector clone src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 11.0) ||
        !top_vector_set(&src, 1, 22.0) ||
        !top_vector_set(&src, 2, 33.0)) {
        ml_print_test_summary("top_vector clone src setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    top_vector_set_empty(&dst);
    if (!top_vector_clone(&dst, &src)) {
        ml_print_test_summary("top_vector clone", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_same_shape(&src, &dst)) {
        ml_print_test_summary("top_vector clone same-shape", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_equal(&src, &dst)) {
        ml_print_test_summary("top_vector clone equality", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&dst, 1, 999.0)) {
        ml_print_test_summary("top_vector clone independence setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&src, 1, &value) || value != 22.0) {
        ml_print_test_summary("top_vector clone independence", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&dst);

    /* Distinct owners that claim the same allocation must be rejected before
     * clone destroys dst and invalidates src's storage. */
    dst = src;
    original_data = src.data;
    if (top_vector_clone(&dst, &src) || !top_vector_is_valid(&src) ||
        src.data != original_data || src.data[0] != 11.0 ||
        src.data[2] != 33.0) {
        ml_print_test_summary("top_vector clone shared-owner rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_set_empty(&dst);

    /* Invalid destination metadata must be rejected without reaching
     * destroy/free or replacing either field. */
    dst.length = 1u;
    dst.data = NULL;
    if (top_vector_clone(&dst, &src) || dst.length != 1u || dst.data != NULL ||
        !top_vector_is_valid(&src) || src.data != original_data) {
        ml_print_test_summary("top_vector clone invalid-dst rejection", ML_STATUS_ERROR);
        top_vector_set_empty(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_set_empty(&dst);
    top_vector_destroy(&src);

    /*
     * Test 9: swap exchanges ownership/state in O(1)
     */
    if (!top_vector_create(&src, 2)) {
        ml_print_test_summary("top_vector swap src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector swap dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 5.0) ||
        !top_vector_set(&src, 1, 6.0)) {
        ml_print_test_summary("top_vector swap src setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&dst, 0, 7.0) ||
        !top_vector_set(&dst, 1, 8.0) ||
        !top_vector_set(&dst, 2, 9.0)) {
        ml_print_test_summary("top_vector swap dst setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_swap(&src, &dst)) {
        ml_print_test_summary("top_vector swap", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (src.length != 3 || dst.length != 2) {
        ml_print_test_summary("top_vector swap length exchange", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&src, 0, &value) || value != 7.0) {
        ml_print_test_summary("top_vector swap src index 0", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&src, 1, &value) || value != 8.0) {
        ml_print_test_summary("top_vector swap src index 1", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&src, 2, &value) || value != 9.0) {
        ml_print_test_summary("top_vector swap src index 2", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 0, &value) || value != 5.0) {
        ml_print_test_summary("top_vector swap dst index 0", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 1, &value) || value != 6.0) {
        ml_print_test_summary("top_vector swap dst index 1", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 10: dot product
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector dot src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector dot dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 4.0) ||
        !top_vector_set(&dst, 1, 5.0) ||
        !top_vector_set(&dst, 2, 6.0)) {
        ml_print_test_summary("top_vector dot setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_dot(&src, &dst, &value) || value != 32.0) {
        ml_print_test_summary("top_vector dot", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_vector_dot(&src, &dst, &src.data[1]) ||
        !top_vector_is_valid(&src) || src.data != original_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 || src.data[2] != 3.0) {
        ml_print_test_summary("top_vector dot lhs-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = dst.data;
    if (top_vector_dot(&src, &dst, &dst.data[2]) ||
        !top_vector_is_valid(&dst) || dst.data != original_data ||
        dst.data[0] != 4.0 || dst.data[1] != 5.0 || dst.data[2] != 6.0) {
        ml_print_test_summary("top_vector dot rhs-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_data = src.data;
    if (top_vector_dot(&src, &dst, (double*)&src) ||
        !top_vector_is_valid(&src) || src.length != 3u ||
        src.data != original_data) {
        ml_print_test_summary("top_vector dot object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 11: sum
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.5) ||
        !top_vector_set(&vec, 1, 2.5) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector sum setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sum(&vec, &value) || value != 11.0) {
        ml_print_test_summary("top_vector sum", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_sum(&vec, &vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 1.5 || vec.data[1] != 2.5 ||
        vec.data[2] != 3.0 || vec.data[3] != 4.0) {
        ml_print_test_summary("top_vector sum data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_sum(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector sum object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    value = -1.0;
    if (!top_vector_sum(&vec, &value) || value != 0.0) {
        ml_print_test_summary("top_vector sum empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 12: scale
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector scale create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 2.0) ||
        !top_vector_set(&vec, 1, -1.0) ||
        !top_vector_set(&vec, 2, 4.0)) {
        ml_print_test_summary("top_vector scale setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_scale(&vec, 0.5)) {
        ml_print_test_summary("top_vector scale", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 1.0) {
        ml_print_test_summary("top_vector scale index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != -0.5) {
        ml_print_test_summary("top_vector scale index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 2.0) {
        ml_print_test_summary("top_vector scale index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 13: add_inplace
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector add src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector add dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 10.0) ||
        !top_vector_set(&dst, 1, 20.0) ||
        !top_vector_set(&dst, 2, 30.0)) {
        ml_print_test_summary("top_vector add setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_add_inplace(&dst, &src)) {
        ml_print_test_summary("top_vector add", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 0, &value) || value != 11.0) {
        ml_print_test_summary("top_vector add index 0", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 1, &value) || value != 22.0) {
        ml_print_test_summary("top_vector add index 1", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 2, &value) || value != 33.0) {
        ml_print_test_summary("top_vector add index 2", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 14: sub_inplace
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector sub src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector sub dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 10.0) ||
        !top_vector_set(&dst, 1, 20.0) ||
        !top_vector_set(&dst, 2, 30.0)) {
        ml_print_test_summary("top_vector sub setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sub_inplace(&dst, &src)) {
        ml_print_test_summary("top_vector sub", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 0, &value) || value != 9.0) {
        ml_print_test_summary("top_vector sub index 0", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 1, &value) || value != 18.0) {
        ml_print_test_summary("top_vector sub index 1", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 2, &value) || value != 27.0) {
        ml_print_test_summary("top_vector sub index 2", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 15: axpy
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector axpy x create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector axpy y create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 2.0) ||
        !top_vector_set(&src, 1, 4.0) ||
        !top_vector_set(&src, 2, 6.0) ||
        !top_vector_set(&dst, 0, 1.0) ||
        !top_vector_set(&dst, 1, 1.0) ||
        !top_vector_set(&dst, 2, 1.0)) {
        ml_print_test_summary("top_vector axpy setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_axpy(&dst, 0.5, &src)) {
        ml_print_test_summary("top_vector axpy", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 0, &value) || value != 2.0) {
        ml_print_test_summary("top_vector axpy index 0", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 1, &value) || value != 3.0) {
        ml_print_test_summary("top_vector axpy index 1", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 2, &value) || value != 4.0) {
        ml_print_test_summary("top_vector axpy index 2", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 16: hadamard_inplace
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector hadamard rhs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector hadamard vec create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 5.0) ||
        !top_vector_set(&src, 1, 6.0) ||
        !top_vector_set(&src, 2, 7.0) ||
        !top_vector_set(&dst, 0, 2.0) ||
        !top_vector_set(&dst, 1, 3.0) ||
        !top_vector_set(&dst, 2, 4.0)) {
        ml_print_test_summary("top_vector hadamard setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_hadamard_inplace(&dst, &src)) {
        ml_print_test_summary("top_vector hadamard", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 0, &value) || value != 10.0) {
        ml_print_test_summary("top_vector hadamard index 0", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 1, &value) || value != 18.0) {
        ml_print_test_summary("top_vector hadamard index 1", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&dst, 2, &value) || value != 28.0) {
        ml_print_test_summary("top_vector hadamard index 2", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 17: negate_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector negate create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 2.0) ||
        !top_vector_set(&vec, 1, -3.0) ||
        !top_vector_set(&vec, 2, 0.5)) {
        ml_print_test_summary("top_vector negate setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_negate_inplace(&vec)) {
        ml_print_test_summary("top_vector negate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != -2.0) {
        ml_print_test_summary("top_vector negate index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 3.0) {
        ml_print_test_summary("top_vector negate index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != -0.5) {
        ml_print_test_summary("top_vector negate index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 18: zero
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector zero create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 4.0) ||
        !top_vector_set(&vec, 1, -2.0) ||
        !top_vector_set(&vec, 2, 8.5)) {
        ml_print_test_summary("top_vector zero setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_zero(&vec)) {
        ml_print_test_summary("top_vector zero", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < vec.length; ++i) {
        if (!top_vector_get(&vec, i, &value) || value != 0.0) {
            ml_print_test_summary("top_vector zero verification", ML_STATUS_ERROR);
            top_vector_destroy(&vec);
            return ML_STATUS_ERROR;
        }
    }

    top_vector_destroy(&vec);

    /*
     * Test 19: mean
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector mean create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 2.0) ||
        !top_vector_set(&vec, 1, 4.0) ||
        !top_vector_set(&vec, 2, 6.0) ||
        !top_vector_set(&vec, 3, 8.0)) {
        ml_print_test_summary("top_vector mean setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_mean(&vec, &value) || value != 5.0) {
        ml_print_test_summary("top_vector mean", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_mean(&vec, &vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 2.0 || vec.data[1] != 4.0 ||
        vec.data[2] != 6.0 || vec.data[3] != 8.0) {
        ml_print_test_summary("top_vector mean data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_mean(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector mean object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fill(&vec, 1e308) ||
        !top_vector_mean(&vec, &value) || value != 1e308) {
        ml_print_test_summary("top_vector mean avoids finite same-sign sum overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e308) ||
        !top_vector_set(&vec, 1, -1e308) ||
        !top_vector_set(&vec, 2, 1.0) ||
        !top_vector_set(&vec, 3, 1.0) ||
        !top_vector_mean(&vec, &value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_vector mean avoids opposite-sign delta overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_mean(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector mean empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 20: l1_norm
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector l1 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, -3.5) ||
        !top_vector_set(&vec, 3, 4.5)) {
        ml_print_test_summary("top_vector l1 setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_l1_norm(&vec, &value) || value != 11.0) {
        ml_print_test_summary("top_vector l1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_l1_norm(&vec, &vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != -1.0 || vec.data[1] != 2.0 ||
        vec.data[2] != -3.5 || vec.data[3] != 4.5) {
        ml_print_test_summary("top_vector l1 data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_l1_norm(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector l1 object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_l1_norm(&vec, &value) || value != 0.0) {
        ml_print_test_summary("top_vector l1 empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 21: max_abs
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector max-abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 7.0) ||
        !top_vector_set(&vec, 2, -4.0) ||
        !top_vector_set(&vec, 3, 6.5)) {
        ml_print_test_summary("top_vector max-abs setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_max_abs(&vec, &value) || value != 7.0) {
        ml_print_test_summary("top_vector max-abs", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_max_abs(&vec, &vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != -1.0 || vec.data[1] != 7.0 ||
        vec.data[2] != -4.0 || vec.data[3] != 6.5) {
        ml_print_test_summary("top_vector max-abs data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_max_abs(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector max-abs object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_max_abs(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector max-abs empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 22: argmax_abs
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector argmax-abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 7.0) ||
        !top_vector_set(&vec, 2, -4.0) ||
        !top_vector_set(&vec, 3, -7.0) ||
        !top_vector_set(&vec, 4, 2.0)) {
        ml_print_test_summary("top_vector argmax-abs setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_argmax_abs(&vec, &index) || index != 1) {
        ml_print_test_summary("top_vector argmax-abs", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_argmax_abs(&vec, &vec.length) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector argmax-abs object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_argmax_abs(&vec, (size_t*)&vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != -1.0 || vec.data[1] != 7.0 ||
        vec.data[2] != -4.0 || vec.data[3] != -7.0 ||
        vec.data[4] != 2.0) {
        ml_print_test_summary("top_vector argmax-abs data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    index = 99u;
    if (top_vector_argmax_abs(&vec, &index) || index != 99u) {
        ml_print_test_summary("top_vector argmax-abs empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 23: min
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector min create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0) ||
        !top_vector_set(&vec, 1, -2.0) ||
        !top_vector_set(&vec, 2, 7.0) ||
        !top_vector_set(&vec, 3, -5.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector min setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_min(&vec, &value) || value != -5.0) {
        ml_print_test_summary("top_vector min", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_min(&vec, &vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 3.0 || vec.data[1] != -2.0 ||
        vec.data[2] != 7.0 || vec.data[3] != -5.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector min data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_min(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector min object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_min(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector min empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 24: max
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector max create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0) ||
        !top_vector_set(&vec, 1, -2.0) ||
        !top_vector_set(&vec, 2, 7.0) ||
        !top_vector_set(&vec, 3, -5.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector max setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_max(&vec, &value) || value != 7.0) {
        ml_print_test_summary("top_vector max", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_max(&vec, &vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 3.0 || vec.data[1] != -2.0 ||
        vec.data[2] != 7.0 || vec.data[3] != -5.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector max data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_max(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector max object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_max(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector max empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 25: argmin
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector argmin create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0) ||
        !top_vector_set(&vec, 1, -2.0) ||
        !top_vector_set(&vec, 2, 7.0) ||
        !top_vector_set(&vec, 3, -5.0) ||
        !top_vector_set(&vec, 4, -5.0)) {
        ml_print_test_summary("top_vector argmin setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_argmin(&vec, &index) || index != 3) {
        ml_print_test_summary("top_vector argmin", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_argmin(&vec, &vec.length) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector argmin object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_argmin(&vec, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 3.0 || vec.data[1] != -2.0 ||
        vec.data[2] != 7.0 || vec.data[3] != -5.0 ||
        vec.data[4] != -5.0) {
        ml_print_test_summary("top_vector argmin data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    index = 99u;
    if (top_vector_argmin(&vec, &index) || index != 99u) {
        ml_print_test_summary("top_vector argmin empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 26: argmax
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector argmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0) ||
        !top_vector_set(&vec, 1, 7.0) ||
        !top_vector_set(&vec, 2, 7.0) ||
        !top_vector_set(&vec, 3, -5.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector argmax setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_argmax(&vec, &index) || index != 1) {
        ml_print_test_summary("top_vector argmax", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_argmax(&vec, &vec.length) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector argmax object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_argmax(&vec, (size_t*)&vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 3.0 || vec.data[1] != 7.0 ||
        vec.data[2] != 7.0 || vec.data[3] != -5.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector argmax data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    index = 99u;
    if (top_vector_argmax(&vec, &index) || index != 99u) {
        ml_print_test_summary("top_vector argmax empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 27: range
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector range create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0) ||
        !top_vector_set(&vec, 1, -2.0) ||
        !top_vector_set(&vec, 2, 7.0) ||
        !top_vector_set(&vec, 3, -5.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector range setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_range(&vec, &value) || value != 12.0) {
        ml_print_test_summary("top_vector range", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_range(&vec, &vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 3.0 || vec.data[1] != -2.0 ||
        vec.data[2] != 7.0 || vec.data[3] != -5.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector range data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_range(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector range object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_range(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector range empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 28: variance_population
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector var-pop create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 4.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector var-pop setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_variance_population(&vec, &value) || value != 4.0) {
        ml_print_test_summary("top_vector var-pop", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_variance_population(&vec, &vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 0.0 ||
        vec.data[2] != 4.0 || vec.data[3] != 4.0) {
        ml_print_test_summary("top_vector var-pop data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_variance_population(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector var-pop object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e154) ||
        !top_vector_set(&vec, 1, -1e154) ||
        !top_vector_set(&vec, 2, 0.0) ||
        !top_vector_set(&vec, 3, 0.0) ||
        !top_vector_variance_population(&vec, &value) || !isfinite(value) ||
        fabs(value - (0.5 * 1e308)) / (0.5 * 1e308) > 1e-12) {
        ml_print_test_summary("top_vector var-pop avoids finite overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_variance_population(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector var-pop empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 29: stddev_population
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector std-pop create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 4.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector std-pop setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_stddev_population(&vec, &value) || value != 2.0) {
        ml_print_test_summary("top_vector std-pop", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_stddev_population(&vec, &vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 0.0 ||
        vec.data[2] != 4.0 || vec.data[3] != 4.0) {
        ml_print_test_summary("top_vector std-pop data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_stddev_population(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector std-pop object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e308) ||
        !top_vector_set(&vec, 1, -1e308) ||
        !top_vector_set(&vec, 2, 0.0) ||
        !top_vector_set(&vec, 3, 0.0) ||
        !top_vector_stddev_population(&vec, &value) || !isfinite(value) ||
        fabs(value - (1e308 / sqrt(2.0))) /
            (1e308 / sqrt(2.0)) > 1e-12) {
        ml_print_test_summary("top_vector std-pop avoids variance overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_stddev_population(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector std-pop empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 30: variance_sample
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector var-sample create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 4.0)) {
        ml_print_test_summary("top_vector var-sample setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_variance_sample(&vec, &value) || value != 4.0) {
        ml_print_test_summary("top_vector var-sample", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_variance_sample(&vec, &vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 2.0 || vec.data[2] != 4.0) {
        ml_print_test_summary("top_vector var-sample data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_variance_sample(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 3u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector var-sample object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e154) ||
        !top_vector_set(&vec, 1, -1e154) ||
        !top_vector_set(&vec, 2, 0.0) ||
        !top_vector_variance_sample(&vec, &value) || !isfinite(value) ||
        fabs(value - 1e308) / 1e308 > 1e-12) {
        ml_print_test_summary("top_vector var-sample avoids finite overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 1)) {
        ml_print_test_summary("top_vector var-sample short create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0)) {
        ml_print_test_summary("top_vector var-sample short setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    value = 123.0;
    if (top_vector_variance_sample(&vec, &value) || value != 123.0 ||
        !top_vector_is_valid(&vec) || vec.data[0] != 3.0) {
        ml_print_test_summary("top_vector var-sample short rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 31: stddev_sample
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector std-sample create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 4.0)) {
        ml_print_test_summary("top_vector std-sample setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_stddev_sample(&vec, &value) || value != 2.0) {
        ml_print_test_summary("top_vector std-sample", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_stddev_sample(&vec, &vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 2.0 || vec.data[2] != 4.0) {
        ml_print_test_summary("top_vector std-sample data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_stddev_sample(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 3u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector std-sample object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e308) ||
        !top_vector_set(&vec, 1, -1e308) ||
        !top_vector_set(&vec, 2, 0.0) ||
        !top_vector_stddev_sample(&vec, &value) || !isfinite(value) ||
        fabs(value - 1e308) / 1e308 > 1e-12) {
        ml_print_test_summary("top_vector std-sample avoids variance overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 1)) {
        ml_print_test_summary("top_vector std-sample short create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0)) {
        ml_print_test_summary("top_vector std-sample short setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    value = 123.0;
    if (top_vector_stddev_sample(&vec, &value) || value != 123.0 ||
        !top_vector_is_valid(&vec) || vec.data[0] != 3.0) {
        ml_print_test_summary("top_vector std-sample short rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 32: center_inplace
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector center create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 2.0) ||
        !top_vector_set(&vec, 1, 4.0) ||
        !top_vector_set(&vec, 2, 6.0) ||
        !top_vector_set(&vec, 3, 8.0)) {
        ml_print_test_summary("top_vector center setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_center_inplace(&vec)) {
        ml_print_test_summary("top_vector center", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != -3.0) {
        ml_print_test_summary("top_vector center index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != -1.0) {
        ml_print_test_summary("top_vector center index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector center index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 3.0) {
        ml_print_test_summary("top_vector center index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sum(&vec, &value) || value != 0.0) {
        ml_print_test_summary("top_vector center zero-sum", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector center overflow create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.7e308) ||
        !top_vector_set(&vec, 1, -1.7e308) ||
        !top_vector_set(&vec, 2, -1.7e308) ||
        top_vector_center_inplace(&vec) ||
        vec.data[0] != 1.7e308 ||
        vec.data[1] != -1.7e308 || vec.data[2] != -1.7e308) {
        ml_print_test_summary("top_vector center overflow rejection is atomic", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, NAN) ||
        top_vector_center_inplace(&vec) || !isnan(vec.data[0]) ||
        vec.data[1] != -1.7e308 || vec.data[2] != -1.7e308) {
        ml_print_test_summary("top_vector center nonfinite rejection is atomic", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_center_inplace(&vec)) {
        ml_print_test_summary("top_vector center empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 33: same-shape helper rejection case + math-op rejection
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector mismatch src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 5)) {
        ml_print_test_summary("top_vector mismatch dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (top_vector_same_shape(&src, &dst)) {
        ml_print_test_summary("top_vector same-shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_copy(&dst, &src)) {
        ml_print_test_summary("top_vector mismatched copy rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_equal(&src, &dst)) {
        ml_print_test_summary("top_vector equal shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_dot(&src, &dst, &value)) {
        ml_print_test_summary("top_vector dot shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_add_inplace(&src, &dst)) {
        ml_print_test_summary("top_vector add shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_sub_inplace(&src, &dst)) {
        ml_print_test_summary("top_vector sub shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_axpy(&src, 2.0, &dst)) {
        ml_print_test_summary("top_vector axpy shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_hadamard_inplace(&src, &dst)) {
        ml_print_test_summary("top_vector hadamard shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_distance_squared(&src, &dst, &value)) {
        ml_print_test_summary("top_vector dist-squared shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_distance_l2(&src, &dst, &value)) {
        ml_print_test_summary("top_vector dist-l2 shape rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 34: resize grow preserves prefix and zero-fills new slots
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector resize-grow create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector resize-grow setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_resize(&vec, 5)) {
        ml_print_test_summary("top_vector resize grow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (vec.length != 5 || !top_vector_is_valid(&vec)) {
        ml_print_test_summary("top_vector resize-grow validity", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 1.0) {
        ml_print_test_summary("top_vector resize-grow preserve index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 2.0) {
        ml_print_test_summary("top_vector resize-grow preserve index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 3.0) {
        ml_print_test_summary("top_vector resize-grow preserve index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 0.0) {
        ml_print_test_summary("top_vector resize-grow zero-fill index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 4, &value) || value != 0.0) {
        ml_print_test_summary("top_vector resize-grow zero-fill index 4", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 35: resize shrink preserves prefix
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector resize-shrink create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 10.0) ||
        !top_vector_set(&vec, 1, 20.0) ||
        !top_vector_set(&vec, 2, 30.0) ||
        !top_vector_set(&vec, 3, 40.0) ||
        !top_vector_set(&vec, 4, 50.0)) {
        ml_print_test_summary("top_vector resize-shrink setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_resize(&vec, 2)) {
        ml_print_test_summary("top_vector resize shrink", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (vec.length != 2 || !top_vector_is_valid(&vec)) {
        ml_print_test_summary("top_vector resize-shrink validity", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 10.0) {
        ml_print_test_summary("top_vector resize-shrink preserve index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 20.0) {
        ml_print_test_summary("top_vector resize-shrink preserve index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_get(&vec, 2, &value)) {
        ml_print_test_summary("top_vector resize-shrink bounds", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 36: shift_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector shift create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector shift setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_shift_inplace(&vec, -2.0)) {
        ml_print_test_summary("top_vector shift", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != -1.0) {
        ml_print_test_summary("top_vector shift index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_vector shift index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector shift index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 37: standardize_population_inplace
     */
    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector std-pop-inplace create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 3.0)) {
        ml_print_test_summary("top_vector std-pop-inplace setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_standardize_population_inplace(&vec)) {
        ml_print_test_summary("top_vector std-pop-inplace", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != -1.0) {
        ml_print_test_summary("top_vector std-pop-inplace index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 1.0) {
        ml_print_test_summary("top_vector std-pop-inplace index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector std-pop-inplace large create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.7e308) ||
        !top_vector_set(&vec, 1, -1.7e308) ||
        !top_vector_set(&vec, 2, -1.7e308) ||
        !top_vector_standardize_population_inplace(&vec) ||
        !isfinite(vec.data[0]) || !isfinite(vec.data[1]) ||
        !isfinite(vec.data[2]) ||
        fabs(vec.data[0] - sqrt(2.0)) > 1e-12 ||
        fabs(vec.data[1] + (1.0 / sqrt(2.0))) > 1e-12 ||
        fabs(vec.data[2] + (1.0 / sqrt(2.0))) > 1e-12) {
        ml_print_test_summary("top_vector std-pop-inplace avoids deviation overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector std-pop-inplace constant create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fill(&vec, 5.0)) {
        ml_print_test_summary("top_vector std-pop-inplace constant setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_standardize_population_inplace(&vec)) {
        ml_print_test_summary("top_vector std-pop-inplace constant rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, NAN) ||
        top_vector_standardize_population_inplace(&vec) ||
        !isnan(vec.data[0]) || vec.data[1] != 5.0 || vec.data[2] != 5.0) {
        ml_print_test_summary("top_vector std-pop-inplace nonfinite rejection is atomic", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 38: standardize_sample_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector std-sample-inplace create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector std-sample-inplace setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_standardize_sample_inplace(&vec)) {
        ml_print_test_summary("top_vector std-sample-inplace", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != -1.0) {
        ml_print_test_summary("top_vector std-sample-inplace index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_vector std-sample-inplace index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector std-sample-inplace index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector std-sample-inplace large create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.7e308) ||
        !top_vector_set(&vec, 1, -1.7e308) ||
        !top_vector_set(&vec, 2, -1.7e308) ||
        !top_vector_set(&vec, 3, -1.7e308) ||
        !top_vector_standardize_sample_inplace(&vec) ||
        !isfinite(vec.data[0]) || !isfinite(vec.data[1]) ||
        !isfinite(vec.data[2]) || !isfinite(vec.data[3]) ||
        fabs(vec.data[0] - 1.5) > 1e-12 ||
        fabs(vec.data[1] + 0.5) > 1e-12 ||
        fabs(vec.data[2] + 0.5) > 1e-12 ||
        fabs(vec.data[3] + 0.5) > 1e-12) {
        ml_print_test_summary("top_vector std-sample-inplace avoids deviation overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, NAN) ||
        top_vector_standardize_sample_inplace(&vec) ||
        !isnan(vec.data[0]) || vec.data[1] != -0.5 ||
        vec.data[2] != -0.5 || vec.data[3] != -0.5) {
        ml_print_test_summary("top_vector std-sample-inplace nonfinite rejection is atomic", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 1)) {
        ml_print_test_summary("top_vector std-sample-inplace short create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 4.0)) {
        ml_print_test_summary("top_vector std-sample-inplace short setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_standardize_sample_inplace(&vec)) {
        ml_print_test_summary("top_vector std-sample-inplace short rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 39: minmax_scale_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector minmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 2.0) ||
        !top_vector_set(&vec, 1, 4.0) ||
        !top_vector_set(&vec, 2, 6.0)) {
        ml_print_test_summary("top_vector minmax setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_minmax_scale_inplace(&vec)) {
        ml_print_test_summary("top_vector minmax", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_vector minmax index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.5) {
        ml_print_test_summary("top_vector minmax index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector minmax index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector minmax large create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.7e308) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 1.7e308) ||
        !top_vector_minmax_scale_inplace(&vec) ||
        vec.data[0] != 0.0 || vec.data[1] != 0.5 || vec.data[2] != 1.0) {
        ml_print_test_summary("top_vector minmax avoids finite range overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector minmax constant create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fill(&vec, 9.0)) {
        ml_print_test_summary("top_vector minmax constant setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_minmax_scale_inplace(&vec)) {
        ml_print_test_summary("top_vector minmax constant rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, NAN) ||
        top_vector_minmax_scale_inplace(&vec) ||
        !isnan(vec.data[0]) || vec.data[1] != 9.0) {
        ml_print_test_summary("top_vector minmax nonfinite rejection is atomic", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 40: clip_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector clip create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 0.5) ||
        !top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector clip setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_clip_inplace(&vec, -1.0, 1.0)) {
        ml_print_test_summary("top_vector clip", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != -1.0) {
        ml_print_test_summary("top_vector clip index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.5) {
        ml_print_test_summary("top_vector clip index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector clip index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 1)) {
        ml_print_test_summary("top_vector clip invalid-bounds create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0)) {
        ml_print_test_summary("top_vector clip invalid-bounds setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_clip_inplace(&vec, 2.0, -2.0)) {
        ml_print_test_summary("top_vector clip invalid-bounds rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_clip_inplace(&vec, NAN, 1.0) ||
        top_vector_clip_inplace(&vec, -1.0, NAN) || vec.data[0] != 0.0) {
        ml_print_test_summary("top_vector clip NaN-bounds rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 41: all_finite
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector all-finite create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, -2.0) ||
        !top_vector_set(&vec, 2, 3.5)) {
        ml_print_test_summary("top_vector all-finite setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_all_finite(&vec)) {
        ml_print_test_summary("top_vector all-finite finite case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = NAN;
    if (top_vector_all_finite(&vec)) {
        ml_print_test_summary("top_vector all-finite nan rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 42: any_nan
     */
    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector any-nan create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0)) {
        ml_print_test_summary("top_vector any-nan setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_any_nan(&vec)) {
        ml_print_test_summary("top_vector any-nan false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[0] = NAN;
    if (!top_vector_any_nan(&vec)) {
        ml_print_test_summary("top_vector any-nan true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 43: any_inf
     */
    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector any-inf create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0)) {
        ml_print_test_summary("top_vector any-inf setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_any_inf(&vec)) {
        ml_print_test_summary("top_vector any-inf false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = INFINITY;
    if (!top_vector_any_inf(&vec)) {
        ml_print_test_summary("top_vector any-inf true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 44: is_all_zero
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector all-zero create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fill(&vec, 0.0)) {
        ml_print_test_summary("top_vector all-zero setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_all_zero(&vec)) {
        ml_print_test_summary("top_vector all-zero true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 0.25)) {
        ml_print_test_summary("top_vector all-zero mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_all_zero(&vec)) {
        ml_print_test_summary("top_vector all-zero false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 45: equal_tol
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector equal-tol src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector equal-tol dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 1.0001) ||
        !top_vector_set(&dst, 1, 1.9999) ||
        !top_vector_set(&dst, 2, 3.0002)) {
        ml_print_test_summary("top_vector equal-tol setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_equal_tol(&src, &dst, 0.001)) {
        ml_print_test_summary("top_vector equal-tol success", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_equal_tol(&src, &dst, 0.00001)) {
        ml_print_test_summary("top_vector equal-tol tight rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_equal_tol(&src, &dst, -1.0)) {
        ml_print_test_summary("top_vector equal-tol negative tolerance rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_equal_tol(&src, &dst, NAN)) {
        ml_print_test_summary("top_vector equal-tol NaN tolerance rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    dst.data[1] = NAN;
    if (top_vector_equal_tol(&src, &dst, 1.0)) {
        ml_print_test_summary("top_vector equal-tol nonfinite rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 46: count_nonzero
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-nonzero create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, -3.0) ||
        !top_vector_set(&vec, 3, 0.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector count-nonzero setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_count_nonzero(&vec, &count_value) || count_value != 3) {
        ml_print_test_summary("top_vector count-nonzero", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_nonzero(&vec, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 2.0 ||
        vec.data[2] != -3.0 || vec.data[3] != 0.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector count-nonzero data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_nonzero(&vec, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-nonzero object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_nonzero(&vec, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-nonzero empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 47: count_zero
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-zero create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, -3.0) ||
        !top_vector_set(&vec, 3, 0.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector count-zero setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_count_zero(&vec, &count_value) || count_value != 2) {
        ml_print_test_summary("top_vector count-zero", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_zero(&vec, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 2.0 ||
        vec.data[2] != -3.0 || vec.data[3] != 0.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector count-zero data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_zero(&vec, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-zero object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_zero(&vec, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-zero empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 48: sparsity
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector sparsity create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, -3.0) ||
        !top_vector_set(&vec, 3, 0.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector sparsity setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sparsity(&vec, &value) || value != 0.4) {
        ml_print_test_summary("top_vector sparsity", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_sparsity(&vec, &vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 2.0 ||
        vec.data[2] != -3.0 || vec.data[3] != 0.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector sparsity data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_sparsity(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector sparsity object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_sparsity(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector sparsity empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 49: density
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector density create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, -3.0) ||
        !top_vector_set(&vec, 3, 0.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector density setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_density(&vec, &value) || value != 0.6) {
        ml_print_test_summary("top_vector density", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_density(&vec, &vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 2.0 ||
        vec.data[2] != -3.0 || vec.data[3] != 0.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector density data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_density(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector density object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_density(&vec, &value) || value != 123.0) {
        ml_print_test_summary("top_vector density empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 50: is_nonnegative
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector nonnegative create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.5)) {
        ml_print_test_summary("top_vector nonnegative setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_nonnegative(&vec)) {
        ml_print_test_summary("top_vector nonnegative true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 1, -1.0)) {
        ml_print_test_summary("top_vector nonnegative mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_nonnegative(&vec)) {
        ml_print_test_summary("top_vector nonnegative false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_is_nonnegative(&vec)) {
        ml_print_test_summary("top_vector nonnegative empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 51: count_positive
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-positive create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, -3.0) ||
        !top_vector_set(&vec, 3, 0.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector count-positive setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_count_positive(&vec, &count_value) || count_value != 2) {
        ml_print_test_summary("top_vector count-positive", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_positive(&vec, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 2.0 ||
        vec.data[2] != -3.0 || vec.data[3] != 0.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector count-positive data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_positive(&vec, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-positive object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_positive(&vec, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-positive empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 52: count_negative
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-negative create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, -3.0) ||
        !top_vector_set(&vec, 3, 0.0) ||
        !top_vector_set(&vec, 4, 4.0)) {
        ml_print_test_summary("top_vector count-negative setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_count_negative(&vec, &count_value) || count_value != 1) {
        ml_print_test_summary("top_vector count-negative", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_negative(&vec, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 2.0 ||
        vec.data[2] != -3.0 || vec.data[3] != 0.0 ||
        vec.data[4] != 4.0) {
        ml_print_test_summary("top_vector count-negative data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_negative(&vec, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-negative object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_negative(&vec, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-negative empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 53: has_positive
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector has-positive create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 2.0)) {
        ml_print_test_summary("top_vector has-positive setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_has_positive(&vec)) {
        ml_print_test_summary("top_vector has-positive true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 0.0)) {
        ml_print_test_summary("top_vector has-positive mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_has_positive(&vec)) {
        ml_print_test_summary("top_vector has-positive false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_has_positive(&vec)) {
        ml_print_test_summary("top_vector has-positive empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 54: has_negative
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector has-negative create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 2.0)) {
        ml_print_test_summary("top_vector has-negative setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_has_negative(&vec)) {
        ml_print_test_summary("top_vector has-negative true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0)) {
        ml_print_test_summary("top_vector has-negative mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_has_negative(&vec)) {
        ml_print_test_summary("top_vector has-negative false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_has_negative(&vec)) {
        ml_print_test_summary("top_vector has-negative empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 55: has_mixed_signs
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector mixed-signs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 1.0)) {
        ml_print_test_summary("top_vector mixed-signs setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_has_mixed_signs(&vec)) {
        ml_print_test_summary("top_vector mixed-signs true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0)) {
        ml_print_test_summary("top_vector mixed-signs mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_has_mixed_signs(&vec)) {
        ml_print_test_summary("top_vector mixed-signs false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_has_mixed_signs(&vec)) {
        ml_print_test_summary("top_vector mixed-signs empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
        /*
     * Test 56: abs_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector abs create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 3.5) ||
        !top_vector_set(&vec, 2, -0.5)) {
        ml_print_test_summary("top_vector abs setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_abs_inplace(&vec)) {
        ml_print_test_summary("top_vector abs", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 2.0) {
        ml_print_test_summary("top_vector abs index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 3.5) {
        ml_print_test_summary("top_vector abs index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 0.5) {
        ml_print_test_summary("top_vector abs index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 57: sign_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector sign create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 4.0)) {
        ml_print_test_summary("top_vector sign setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sign_inplace(&vec)) {
        ml_print_test_summary("top_vector sign", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != -1.0) {
        ml_print_test_summary("top_vector sign index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_vector sign index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector sign index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 58: threshold_binary_inplace
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector threshold create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.5) ||
        !top_vector_set(&vec, 2, 0.7) ||
        !top_vector_set(&vec, 3, 2.0)) {
        ml_print_test_summary("top_vector threshold setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_threshold_binary_inplace(&vec, 0.5)) {
        ml_print_test_summary("top_vector threshold", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_vector threshold index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 1.0) {
        ml_print_test_summary("top_vector threshold index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector threshold index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 1.0) {
        ml_print_test_summary("top_vector threshold index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 59: lower_bound_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector lower-bound create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 0.5) ||
        !top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector lower-bound setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_lower_bound_inplace(&vec, 1.0)) {
        ml_print_test_summary("top_vector lower-bound", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 1.0) {
        ml_print_test_summary("top_vector lower-bound index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 1.0) {
        ml_print_test_summary("top_vector lower-bound index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 3.0) {
        ml_print_test_summary("top_vector lower-bound index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 60: upper_bound_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector upper-bound create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 0.5) ||
        !top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector upper-bound setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_upper_bound_inplace(&vec, 1.0)) {
        ml_print_test_summary("top_vector upper-bound", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != -2.0) {
        ml_print_test_summary("top_vector upper-bound index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.5) {
        ml_print_test_summary("top_vector upper-bound index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector upper-bound index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);
    /*
     * Test 61: swap_elements
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector swap-elements create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 10.0) ||
        !top_vector_set(&vec, 1, 20.0) ||
        !top_vector_set(&vec, 2, 30.0) ||
        !top_vector_set(&vec, 3, 40.0)) {
        ml_print_test_summary("top_vector swap-elements setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_swap_elements(&vec, 1, 3)) {
        ml_print_test_summary("top_vector swap-elements", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 40.0) {
        ml_print_test_summary("top_vector swap-elements index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 20.0) {
        ml_print_test_summary("top_vector swap-elements index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_swap_elements(&vec, 0, 10)) {
        ml_print_test_summary("top_vector swap-elements bounds rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 62: reverse_inplace
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector reverse create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0) ||
        !top_vector_set(&vec, 4, 5.0)) {
        ml_print_test_summary("top_vector reverse setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_reverse_inplace(&vec)) {
        ml_print_test_summary("top_vector reverse", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 5.0) {
        ml_print_test_summary("top_vector reverse index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 4.0) {
        ml_print_test_summary("top_vector reverse index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 3.0) {
        ml_print_test_summary("top_vector reverse index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 2.0) {
        ml_print_test_summary("top_vector reverse index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 4, &value) || value != 1.0) {
        ml_print_test_summary("top_vector reverse index 4", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 63: is_sorted_nondecreasing
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector sorted-check create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 4.0) ||
        !top_vector_set(&vec, 4, 7.0)) {
        ml_print_test_summary("top_vector sorted-check setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_sorted_nondecreasing(&vec)) {
        ml_print_test_summary("top_vector sorted-check true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 3, -1.0)) {
        ml_print_test_summary("top_vector sorted-check mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_sorted_nondecreasing(&vec)) {
        ml_print_test_summary("top_vector sorted-check false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_is_sorted_nondecreasing(&vec)) {
        ml_print_test_summary("top_vector sorted-check empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 64: sort_ascending_inplace
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector sort-asc create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 4.0) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 1.0) ||
        !top_vector_set(&vec, 4, 2.0)) {
        ml_print_test_summary("top_vector sort-asc setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sort_ascending_inplace(&vec)) {
        ml_print_test_summary("top_vector sort-asc", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 1.0) {
        ml_print_test_summary("top_vector sort-asc index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 1.0) {
        ml_print_test_summary("top_vector sort-asc index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 2.0) {
        ml_print_test_summary("top_vector sort-asc index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 3.0) {
        ml_print_test_summary("top_vector sort-asc index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 4, &value) || value != 4.0) {
        ml_print_test_summary("top_vector sort-asc index 4", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_sorted_nondecreasing(&vec)) {
        ml_print_test_summary("top_vector sort-asc verification", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 65: sort_descending_inplace
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector sort-desc create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 4.0) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 1.0) ||
        !top_vector_set(&vec, 4, 2.0)) {
        ml_print_test_summary("top_vector sort-desc setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sort_descending_inplace(&vec)) {
        ml_print_test_summary("top_vector sort-desc", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 4.0) {
        ml_print_test_summary("top_vector sort-desc index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 3.0) {
        ml_print_test_summary("top_vector sort-desc index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 2.0) {
        ml_print_test_summary("top_vector sort-desc index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 1.0) {
        ml_print_test_summary("top_vector sort-desc index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 4, &value) || value != 1.0) {
        ml_print_test_summary("top_vector sort-desc index 4", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);
        /*
     * Test 66: relu_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector relu create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 3.5)) {
        ml_print_test_summary("top_vector relu setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_relu_inplace(&vec)) {
        ml_print_test_summary("top_vector relu", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_vector relu index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_vector relu index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 3.5) {
        ml_print_test_summary("top_vector relu index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 67: leaky_relu_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector leaky-relu create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector leaky-relu setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_leaky_relu_inplace(&vec, 0.1)) {
        ml_print_test_summary("top_vector leaky-relu", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - (-0.2)) > 1e-12) {
        ml_print_test_summary("top_vector leaky-relu index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_vector leaky-relu index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 3.0) {
        ml_print_test_summary("top_vector leaky-relu index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_leaky_relu_inplace(&vec, -1.0)) {
        ml_print_test_summary("top_vector leaky-relu negative-slope rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 68: sigmoid_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector sigmoid create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 1.0)) {
        ml_print_test_summary("top_vector sigmoid setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sigmoid_inplace(&vec)) {
        ml_print_test_summary("top_vector sigmoid", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - 0.2689414213699951) > 1e-12) {
        ml_print_test_summary("top_vector sigmoid index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_vector sigmoid index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || fabs(value - 0.7310585786300049) > 1e-12) {
        ml_print_test_summary("top_vector sigmoid index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 69: tanh_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector tanh create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 1.0)) {
        ml_print_test_summary("top_vector tanh setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_tanh_inplace(&vec)) {
        ml_print_test_summary("top_vector tanh", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - (-0.7615941559557649)) > 1e-12) {
        ml_print_test_summary("top_vector tanh index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_vector tanh index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || fabs(value - 0.7615941559557649) > 1e-12) {
        ml_print_test_summary("top_vector tanh index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 70: step_inplace
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector step create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.5) ||
        !top_vector_set(&vec, 2, 0.7) ||
        !top_vector_set(&vec, 3, 0.49)) {
        ml_print_test_summary("top_vector step setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_step_inplace(&vec, 0.5)) {
        ml_print_test_summary("top_vector step", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_vector step index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 1.0) {
        ml_print_test_summary("top_vector step index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector step index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 0.0) {
        ml_print_test_summary("top_vector step index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

        /*
     * Test 71: exp_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector exp create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 1.0)) {
        ml_print_test_summary("top_vector exp setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_exp_inplace(&vec)) {
        ml_print_test_summary("top_vector exp", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - 0.36787944117144233) > 1e-12) {
        ml_print_test_summary("top_vector exp index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_vector exp index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || fabs(value - 2.7182818284590451) > 1e-12) {
        ml_print_test_summary("top_vector exp index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 72: log_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector log create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, exp(1.0)) ||
        !top_vector_set(&vec, 2, exp(2.0))) {
        ml_print_test_summary("top_vector log setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_log_inplace(&vec)) {
        ml_print_test_summary("top_vector log", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_vector log index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_vector log index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || fabs(value - 2.0) > 1e-12) {
        ml_print_test_summary("top_vector log index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector log rejection create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 0.0)) {
        ml_print_test_summary("top_vector log rejection setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_log_inplace(&vec)) {
        ml_print_test_summary("top_vector log nonpositive rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 73: sqrt_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector sqrt create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, 4.0)) {
        ml_print_test_summary("top_vector sqrt setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sqrt_inplace(&vec)) {
        ml_print_test_summary("top_vector sqrt", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_vector sqrt index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_vector sqrt index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || fabs(value - 2.0) > 1e-12) {
        ml_print_test_summary("top_vector sqrt index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector sqrt rejection create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, -1.0)) {
        ml_print_test_summary("top_vector sqrt rejection setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_sqrt_inplace(&vec)) {
        ml_print_test_summary("top_vector sqrt negative rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 74: square_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector square create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -2.0) ||
        !top_vector_set(&vec, 1, 0.5) ||
        !top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector square setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_square_inplace(&vec)) {
        ml_print_test_summary("top_vector square", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - 4.0) > 1e-12) {
        ml_print_test_summary("top_vector square index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || fabs(value - 0.25) > 1e-12) {
        ml_print_test_summary("top_vector square index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || fabs(value - 9.0) > 1e-12) {
        ml_print_test_summary("top_vector square index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 75: softmax_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector softmax create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, 2.0)) {
        ml_print_test_summary("top_vector softmax setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_softmax_inplace(&vec)) {
        ml_print_test_summary("top_vector softmax", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - 0.09003057317038046) > 1e-10) {
        ml_print_test_summary("top_vector softmax index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || fabs(value - 0.24472847105479764) > 1e-10) {
        ml_print_test_summary("top_vector softmax index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || fabs(value - 0.66524095577482190) > 1e-10) {
        ml_print_test_summary("top_vector softmax index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sum(&vec, &value) || fabs(value - 1.0) > 1e-10) {
        ml_print_test_summary("top_vector softmax sum-to-one", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector softmax rejection create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 1.0)) {
        ml_print_test_summary("top_vector softmax rejection setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = NAN;
    if (top_vector_softmax_inplace(&vec)) {
        ml_print_test_summary("top_vector softmax nonfinite rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);
    /*
     * Test 76: clip01_inplace
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector clip01 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.5) ||
        !top_vector_set(&vec, 1, 0.25) ||
        !top_vector_set(&vec, 2, 1.75) ||
        !top_vector_set(&vec, 3, 1.0)) {
        ml_print_test_summary("top_vector clip01 setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_clip01_inplace(&vec)) {
        ml_print_test_summary("top_vector clip01", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_vector clip01 index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.25) {
        ml_print_test_summary("top_vector clip01 index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 1.0) {
        ml_print_test_summary("top_vector clip01 index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 1.0) {
        ml_print_test_summary("top_vector clip01 index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 77: normalize_sum_inplace
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector normalize-sum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 2.0) ||
        !top_vector_set(&vec, 1, 3.0) ||
        !top_vector_set(&vec, 2, 5.0)) {
        ml_print_test_summary("top_vector normalize-sum setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_normalize_sum_inplace(&vec)) {
        ml_print_test_summary("top_vector normalize-sum", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || fabs(value - 0.2) > 1e-12) {
        ml_print_test_summary("top_vector normalize-sum index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || fabs(value - 0.3) > 1e-12) {
        ml_print_test_summary("top_vector normalize-sum index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || fabs(value - 0.5) > 1e-12) {
        ml_print_test_summary("top_vector normalize-sum index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sum(&vec, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_vector normalize-sum sum check", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector normalize-sum large create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fill(&vec, 1e308) ||
        !top_vector_normalize_sum_inplace(&vec) ||
        vec.data[0] != 0.5 || vec.data[1] != 0.5) {
        ml_print_test_summary("top_vector normalize-sum avoids finite sum overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector normalize-sum cancellation create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e308) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, -1e308) ||
        !top_vector_normalize_sum_inplace(&vec) ||
        !isfinite(vec.data[0]) || !isfinite(vec.data[1]) ||
        !isfinite(vec.data[2]) ||
        fabs(vec.data[0] - 1e308) / 1e308 > 1e-12 ||
        vec.data[1] != 1.0 ||
        fabs(vec.data[2] + 1e308) / 1e308 > 1e-12) {
        ml_print_test_summary("top_vector normalize-sum preserves compensated residual", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector normalize-sum zero create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, -1.0)) {
        ml_print_test_summary("top_vector normalize-sum zero setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_normalize_sum_inplace(&vec)) {
        ml_print_test_summary("top_vector normalize-sum zero rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 78: sum_to_one_tol
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector sum-to-one create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.2) ||
        !top_vector_set(&vec, 1, 0.3) ||
        !top_vector_set(&vec, 2, 0.5)) {
        ml_print_test_summary("top_vector sum-to-one setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_sum_to_one_tol(&vec, 1e-12)) {
        ml_print_test_summary("top_vector sum-to-one true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_sum_to_one_tol(&vec, -1.0)) {
        ml_print_test_summary("top_vector sum-to-one negative tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_sum_to_one_tol(&vec, NAN)) {
        ml_print_test_summary("top_vector sum-to-one NaN tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 0.51)) {
        ml_print_test_summary("top_vector sum-to-one mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_sum_to_one_tol(&vec, 1e-4)) {
        ml_print_test_summary("top_vector sum-to-one false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e308) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, -1e308) ||
        !top_vector_sum_to_one_tol(&vec, 1e-12)) {
        ml_print_test_summary("top_vector sum-to-one preserves compensated residual", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 79: is_probability_distribution
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector prob-dist create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.2) ||
        !top_vector_set(&vec, 1, 0.3) ||
        !top_vector_set(&vec, 2, 0.5)) {
        ml_print_test_summary("top_vector prob-dist setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_probability_distribution(&vec, 1e-12)) {
        ml_print_test_summary("top_vector prob-dist true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_probability_distribution(&vec, NAN)) {
        ml_print_test_summary("top_vector prob-dist NaN tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 1, -0.3)) {
        ml_print_test_summary("top_vector prob-dist negative mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_probability_distribution(&vec, 1e-12)) {
        ml_print_test_summary("top_vector prob-dist negative rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector prob-dist nonfinite create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.5) ||
        !top_vector_set(&vec, 1, 0.5)) {
        ml_print_test_summary("top_vector prob-dist nonfinite setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = NAN;
    if (top_vector_is_probability_distribution(&vec, 1e-12)) {
        ml_print_test_summary("top_vector prob-dist nonfinite rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 80: cumsum_inplace
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector cumsum create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector cumsum setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_cumsum_inplace(&vec)) {
        ml_print_test_summary("top_vector cumsum", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 1.0) {
        ml_print_test_summary("top_vector cumsum index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 3.0) {
        ml_print_test_summary("top_vector cumsum index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 6.0) {
        ml_print_test_summary("top_vector cumsum index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 10.0) {
        ml_print_test_summary("top_vector cumsum index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 81: cosine_similarity
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector cosine-sim src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector cosine-sim dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 1.0) ||
        !top_vector_set(&dst, 1, 2.0) ||
        !top_vector_set(&dst, 2, 3.0)) {
        ml_print_test_summary("top_vector cosine-sim setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_cosine_similarity(&src, &dst, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_vector cosine-sim identical", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_src_data = src.data;
    original_dst_data = dst.data;
    if (top_vector_cosine_similarity(&src, &dst, &src.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 || src.data[2] != 3.0 ||
        dst.data[0] != 1.0 || dst.data[1] != 2.0 || dst.data[2] != 3.0) {
        ml_print_test_summary("top_vector cosine-sim first-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_cosine_similarity(&src, &dst, &dst.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[1] != 2.0 || dst.data[1] != 2.0) {
        ml_print_test_summary("top_vector cosine-sim second-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_cosine_similarity(&src, &dst, (double*)&src) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 3u || dst.length != 3u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector cosine-sim first-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_cosine_similarity(&src, &dst, (double*)&dst) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 3u || dst.length != 3u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector cosine-sim second-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1e200) ||
        !top_vector_set(&src, 1, 0.0) ||
        !top_vector_set(&src, 2, 0.0) ||
        !top_vector_set(&dst, 0, 1e200) ||
        !top_vector_set(&dst, 1, 0.0) ||
        !top_vector_set(&dst, 2, 0.0) ||
        !top_vector_cosine_similarity(&src, &dst, &value) || value != 1.0) {
        ml_print_test_summary("top_vector cosine-sim avoids finite overflow", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_zero(&dst)) {
        ml_print_test_summary("top_vector cosine-sim zero setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_cosine_similarity(&src, &dst, &value)) {
        ml_print_test_summary("top_vector cosine-sim zero-norm rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 82: cosine_distance
     */
    if (!top_vector_create(&src, 2)) {
        ml_print_test_summary("top_vector cosine-dist src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 2)) {
        ml_print_test_summary("top_vector cosine-dist dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 0.0) ||
        !top_vector_set(&dst, 0, 0.0) ||
        !top_vector_set(&dst, 1, 1.0)) {
        ml_print_test_summary("top_vector cosine-dist orthogonal setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_cosine_distance(&src, &dst, &value) || fabs(value - 1.0) > 1e-12) {
        ml_print_test_summary("top_vector cosine-dist orthogonal", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_src_data = src.data;
    original_dst_data = dst.data;
    if (top_vector_cosine_distance(&src, &dst, &src.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[0] != 1.0 || src.data[1] != 0.0 ||
        dst.data[0] != 0.0 || dst.data[1] != 1.0) {
        ml_print_test_summary("top_vector cosine-dist first-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_cosine_distance(&src, &dst, &dst.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[1] != 0.0 || dst.data[1] != 1.0) {
        ml_print_test_summary("top_vector cosine-dist second-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_cosine_distance(&src, &dst, (double*)&src) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 2u || dst.length != 2u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector cosine-dist first-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_cosine_distance(&src, &dst, (double*)&dst) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 2u || dst.length != 2u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector cosine-dist second-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&dst, 0, 1.0) ||
        !top_vector_set(&dst, 1, 0.0)) {
        ml_print_test_summary("top_vector cosine-dist identical setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_cosine_distance(&src, &dst, &value) || fabs(value - 0.0) > 1e-12) {
        ml_print_test_summary("top_vector cosine-dist identical", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 83: mae
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector mae src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector mae dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 2.0) ||
        !top_vector_set(&dst, 1, 4.0) ||
        !top_vector_set(&dst, 2, 6.0)) {
        ml_print_test_summary("top_vector mae setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_mae(&src, &dst, &value) || fabs(value - 2.0) > 1e-12) {
        ml_print_test_summary("top_vector mae", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_src_data = src.data;
    original_dst_data = dst.data;
    if (top_vector_mae(&src, &dst, &src.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 || src.data[2] != 3.0 ||
        dst.data[0] != 2.0 || dst.data[1] != 4.0 || dst.data[2] != 6.0) {
        ml_print_test_summary("top_vector mae first-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_mae(&src, &dst, &dst.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[1] != 2.0 || dst.data[1] != 4.0) {
        ml_print_test_summary("top_vector mae second-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_mae(&src, &dst, (double*)&src) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 3u || dst.length != 3u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector mae first-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_mae(&src, &dst, (double*)&dst) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 3u || dst.length != 3u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector mae second-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1e308) ||
        !top_vector_set(&src, 1, 0.0) ||
        !top_vector_set(&src, 2, 0.0) ||
        !top_vector_set(&dst, 0, -1e308) ||
        !top_vector_set(&dst, 1, 0.0) ||
        !top_vector_set(&dst, 2, 0.0) ||
        !top_vector_mae(&src, &dst, &value) ||
        !isfinite(value) ||
        fabs(value - ((2.0 / 3.0) * 1e308)) /
            ((2.0 / 3.0) * 1e308) > 1e-12) {
        ml_print_test_summary("top_vector mae avoids finite overflow", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1e308) ||
        !top_vector_set(&src, 1, 1e-300) ||
        !top_vector_set(&src, 2, 0.0) ||
        !top_vector_set(&dst, 0, 1e308) ||
        !top_vector_set(&dst, 1, 0.0) ||
        !top_vector_set(&dst, 2, 0.0) ||
        !top_vector_mae(&src, &dst, &value) ||
        fabs(value - (1e-300 / 3.0)) / (1e-300 / 3.0) > 1e-12) {
        ml_print_test_summary("top_vector mae preserves tiny isolated error", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 84: mse
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector mse src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector mse dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 2.0) ||
        !top_vector_set(&dst, 1, 4.0) ||
        !top_vector_set(&dst, 2, 6.0)) {
        ml_print_test_summary("top_vector mse setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_mse(&src, &dst, &value) || fabs(value - (14.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_vector mse", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_src_data = src.data;
    original_dst_data = dst.data;
    if (top_vector_mse(&src, &dst, &src.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 || src.data[2] != 3.0 ||
        dst.data[0] != 2.0 || dst.data[1] != 4.0 || dst.data[2] != 6.0) {
        ml_print_test_summary("top_vector mse first-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_mse(&src, &dst, &dst.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[1] != 2.0 || dst.data[1] != 4.0) {
        ml_print_test_summary("top_vector mse second-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_mse(&src, &dst, (double*)&src) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 3u || dst.length != 3u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector mse first-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_mse(&src, &dst, (double*)&dst) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 3u || dst.length != 3u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector mse second-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1e154) ||
        !top_vector_set(&src, 1, 0.0) ||
        !top_vector_set(&src, 2, 0.0) ||
        !top_vector_set(&dst, 0, -1e154) ||
        !top_vector_set(&dst, 1, 0.0) ||
        !top_vector_set(&dst, 2, 0.0) ||
        !top_vector_mse(&src, &dst, &value) || !isfinite(value) ||
        fabs(value - ((4.0 / 3.0) * 1e308)) /
            ((4.0 / 3.0) * 1e308) > 1e-12) {
        ml_print_test_summary("top_vector mse avoids finite overflow", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1e308) ||
        !top_vector_set(&src, 1, 1.0) ||
        !top_vector_set(&src, 2, 0.0) ||
        !top_vector_set(&dst, 0, 1e308) ||
        !top_vector_set(&dst, 1, 0.0) ||
        !top_vector_set(&dst, 2, 0.0) ||
        !top_vector_mse(&src, &dst, &value) ||
        fabs(value - (1.0 / 3.0)) > 1e-12) {
        ml_print_test_summary("top_vector mse preserves isolated finite error", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    /*
     * Test 85: rmse
     */
    if (!top_vector_create(&src, 3)) {
        ml_print_test_summary("top_vector rmse src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 3)) {
        ml_print_test_summary("top_vector rmse dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) ||
        !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&src, 2, 3.0) ||
        !top_vector_set(&dst, 0, 2.0) ||
        !top_vector_set(&dst, 1, 4.0) ||
        !top_vector_set(&dst, 2, 6.0)) {
        ml_print_test_summary("top_vector rmse setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_rmse(&src, &dst, &value) || fabs(value - 2.160246899469287) > 1e-12) {
        ml_print_test_summary("top_vector rmse", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_src_data = src.data;
    original_dst_data = dst.data;
    if (top_vector_rmse(&src, &dst, &src.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 || src.data[2] != 3.0 ||
        dst.data[0] != 2.0 || dst.data[1] != 4.0 || dst.data[2] != 6.0) {
        ml_print_test_summary("top_vector rmse first-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_rmse(&src, &dst, &dst.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[1] != 2.0 || dst.data[1] != 4.0) {
        ml_print_test_summary("top_vector rmse second-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_rmse(&src, &dst, (double*)&src) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 3u || dst.length != 3u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector rmse first-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_rmse(&src, &dst, (double*)&dst) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 3u || dst.length != 3u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector rmse second-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1e200) ||
        !top_vector_set(&src, 1, 0.0) ||
        !top_vector_set(&src, 2, 0.0) ||
        !top_vector_zero(&dst) ||
        !top_vector_rmse(&src, &dst, &value) ||
        fabs(value - (1e200 / sqrt(3.0))) / (1e200 / sqrt(3.0)) > 1e-12) {
        ml_print_test_summary("top_vector rmse avoids finite overflow", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1e308) ||
        !top_vector_set(&src, 1, 1.0) ||
        !top_vector_set(&src, 2, 0.0) ||
        !top_vector_set(&dst, 0, 1e308) ||
        !top_vector_set(&dst, 1, 0.0) ||
        !top_vector_set(&dst, 2, 0.0) ||
        !top_vector_rmse(&src, &dst, &value) ||
        fabs(value - (1.0 / sqrt(3.0))) > 1e-12) {
        ml_print_test_summary("top_vector rmse preserves isolated finite error", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

        /*
     * Test 86: is_binary
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector is-binary create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, 1.0) ||
        !top_vector_set(&vec, 3, 0.0)) {
        ml_print_test_summary("top_vector is-binary setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_binary(&vec)) {
        ml_print_test_summary("top_vector is-binary true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 0.5)) {
        ml_print_test_summary("top_vector is-binary mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_binary(&vec)) {
        ml_print_test_summary("top_vector is-binary false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_is_binary(&vec)) {
        ml_print_test_summary("top_vector is-binary empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 87: make_one_hot
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector make-one-hot create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fill(&vec, 7.0)) {
        ml_print_test_summary("top_vector make-one-hot fill", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_make_one_hot(&vec, 3)) {
        ml_print_test_summary("top_vector make-one-hot", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_vector make-one-hot index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 0.0) {
        ml_print_test_summary("top_vector make-one-hot index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 0.0) {
        ml_print_test_summary("top_vector make-one-hot index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 1.0) {
        ml_print_test_summary("top_vector make-one-hot index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 4, &value) || value != 0.0) {
        ml_print_test_summary("top_vector make-one-hot index 4", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_make_one_hot(&vec, 99)) {
        ml_print_test_summary("top_vector make-one-hot bounds rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 88: is_one_hot
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector is-one-hot create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 0.0) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, 0.0) ||
        !top_vector_set(&vec, 3, 0.0)) {
        ml_print_test_summary("top_vector is-one-hot setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_one_hot(&vec)) {
        ml_print_test_summary("top_vector is-one-hot true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 1.0)) {
        ml_print_test_summary("top_vector is-one-hot second-one mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_one_hot(&vec)) {
        ml_print_test_summary("top_vector is-one-hot second-one rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 0.0) ||
        !top_vector_set(&vec, 1, 0.5)) {
        ml_print_test_summary("top_vector is-one-hot nonbinary mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_one_hot(&vec)) {
        ml_print_test_summary("top_vector is-one-hot nonbinary rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_is_one_hot(&vec)) {
        ml_print_test_summary("top_vector is-one-hot empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 89: class_index
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector class-index create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_make_one_hot(&vec, 4)) {
        ml_print_test_summary("top_vector class-index setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_class_index(&vec, &index) || index != 4) {
        ml_print_test_summary("top_vector class-index", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_class_index(&vec, (size_t*)&vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 0.0 || vec.data[1] != 0.0 ||
        vec.data[2] != 0.0 || vec.data[3] != 0.0 ||
        vec.data[4] != 1.0) {
        ml_print_test_summary("top_vector class-index data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_class_index(&vec, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector class-index object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0)) {
        ml_print_test_summary("top_vector class-index invalid mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    index = 123u;
    if (top_vector_class_index(&vec, &index) || index != 123u) {
        ml_print_test_summary("top_vector class-index invalid rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 90: one_hot_from_argmax_inplace
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector argmax-one-hot create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 9.0) ||
        !top_vector_set(&vec, 2, 9.0) ||
        !top_vector_set(&vec, 3, 2.0)) {
        ml_print_test_summary("top_vector argmax-one-hot setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_one_hot_from_argmax_inplace(&vec)) {
        ml_print_test_summary("top_vector argmax-one-hot", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_vector argmax-one-hot index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 1.0) {
        ml_print_test_summary("top_vector argmax-one-hot index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 0.0) {
        ml_print_test_summary("top_vector argmax-one-hot index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 0.0) {
        ml_print_test_summary("top_vector argmax-one-hot index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_one_hot(&vec)) {
        ml_print_test_summary("top_vector argmax-one-hot final one-hot check", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector argmax-one-hot nonfinite create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0)) {
        ml_print_test_summary("top_vector argmax-one-hot nonfinite setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = NAN;
    if (top_vector_one_hot_from_argmax_inplace(&vec)) {
        ml_print_test_summary("top_vector argmax-one-hot nonfinite rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

        /*
     * Test 91: count_above
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-above create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 1.0) ||
        !top_vector_set(&vec, 3, 2.0) ||
        !top_vector_set(&vec, 4, 3.0)) {
        ml_print_test_summary("top_vector count-above setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_count_above(&vec, 1.0, &count_value) || count_value != 2) {
        ml_print_test_summary("top_vector count-above", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_above(&vec, 1.0, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != -1.0 || vec.data[1] != 0.0 ||
        vec.data[2] != 1.0 || vec.data[3] != 2.0 ||
        vec.data[4] != 3.0) {
        ml_print_test_summary("top_vector count-above data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_above(&vec, 1.0, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-above object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_above(&vec, 1.0, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-above empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 92: count_below
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-below create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 1.0) ||
        !top_vector_set(&vec, 3, 2.0) ||
        !top_vector_set(&vec, 4, 3.0)) {
        ml_print_test_summary("top_vector count-below setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_count_below(&vec, 1.0, &count_value) || count_value != 2) {
        ml_print_test_summary("top_vector count-below", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_below(&vec, 1.0, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != -1.0 || vec.data[1] != 0.0 ||
        vec.data[2] != 1.0 || vec.data[3] != 2.0 ||
        vec.data[4] != 3.0) {
        ml_print_test_summary("top_vector count-below data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_below(&vec, 1.0, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-below object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_below(&vec, 1.0, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-below empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 93: fraction_above
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector fraction-above create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 1.0) ||
        !top_vector_set(&vec, 3, 2.0) ||
        !top_vector_set(&vec, 4, 3.0)) {
        ml_print_test_summary("top_vector fraction-above setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fraction_above(&vec, 1.0, &value) || fabs(value - 0.4) > 1e-12) {
        ml_print_test_summary("top_vector fraction-above", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_fraction_above(&vec, 1.0, &vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != -1.0 || vec.data[1] != 0.0 ||
        vec.data[2] != 1.0 || vec.data[3] != 2.0 ||
        vec.data[4] != 3.0) {
        ml_print_test_summary("top_vector fraction-above data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_fraction_above(&vec, 1.0, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector fraction-above object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_fraction_above(&vec, 1.0, &value) || value != 123.0) {
        ml_print_test_summary("top_vector fraction-above empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 94: fraction_below
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector fraction-below create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, -1.0) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_set(&vec, 2, 1.0) ||
        !top_vector_set(&vec, 3, 2.0) ||
        !top_vector_set(&vec, 4, 3.0)) {
        ml_print_test_summary("top_vector fraction-below setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fraction_below(&vec, 1.0, &value) || fabs(value - 0.4) > 1e-12) {
        ml_print_test_summary("top_vector fraction-below", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_fraction_below(&vec, 1.0, &vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != -1.0 || vec.data[1] != 0.0 ||
        vec.data[2] != 1.0 || vec.data[3] != 2.0 ||
        vec.data[4] != 3.0) {
        ml_print_test_summary("top_vector fraction-below data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_fraction_below(&vec, 1.0, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector fraction-below object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (top_vector_fraction_below(&vec, 1.0, &value) || value != 123.0) {
        ml_print_test_summary("top_vector fraction-below empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 95: count_equal_tol
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-equal-tol create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 1.001) ||
        !top_vector_set(&vec, 2, 0.9995) ||
        !top_vector_set(&vec, 3, 2.0) ||
        !top_vector_set(&vec, 4, -1.0)) {
        ml_print_test_summary("top_vector count-equal-tol setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_count_equal_tol(&vec, 1.0, 0.001, &count_value) || count_value != 3) {
        ml_print_test_summary("top_vector count-equal-tol", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_equal_tol(&vec, 1.0, 0.001, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 1.0 || vec.data[1] != 1.001 ||
        vec.data[2] != 0.9995 || vec.data[3] != 2.0 ||
        vec.data[4] != -1.0) {
        ml_print_test_summary("top_vector count-equal-tol data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_equal_tol(&vec, 1.0, 0.001, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-equal-tol object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    count_value = 123u;
    if (top_vector_count_equal_tol(&vec, 1.0, -1.0, &count_value) ||
        count_value != 123u) {
        ml_print_test_summary("top_vector count-equal-tol negative tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_equal_tol(&vec, 1.0, NAN, &count_value) ||
        count_value != 123u) {
        ml_print_test_summary("top_vector count-equal-tol NaN tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[0] = NAN;
    if (top_vector_count_equal_tol(&vec, 1.0, 0.001, &count_value) ||
        count_value != 123u) {
        ml_print_test_summary("top_vector count-equal-tol nonfinite rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

        /*
     * Test 96: contains_exact
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector contains-exact create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector contains-exact setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_contains_exact(&vec, 2.0)) {
        ml_print_test_summary("top_vector contains-exact true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_contains_exact(&vec, 9.0)) {
        ml_print_test_summary("top_vector contains-exact false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_contains_exact(&vec, 1.0)) {
        ml_print_test_summary("top_vector contains-exact empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 97: contains_tol
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector contains-tol create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 1.0004) ||
        !top_vector_set(&vec, 2, 2.0)) {
        ml_print_test_summary("top_vector contains-tol setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_contains_tol(&vec, 1.0005, 0.0002)) {
        ml_print_test_summary("top_vector contains-tol true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_contains_tol(&vec, 1.0005, 0.00001)) {
        ml_print_test_summary("top_vector contains-tol false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_contains_tol(&vec, 1.0, -1.0)) {
        ml_print_test_summary("top_vector contains-tol negative tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_contains_tol(&vec, 1.0, NAN)) {
        ml_print_test_summary("top_vector contains-tol NaN tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[0] = NAN;
    if (top_vector_contains_tol(&vec, 1.0, 0.001)) {
        ml_print_test_summary("top_vector contains-tol nonfinite rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 98: first_index_of
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector first-index-of create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 4.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 1.0) ||
        !top_vector_set(&vec, 4, 9.0)) {
        ml_print_test_summary("top_vector first-index-of setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_first_index_of(&vec, 2.0, &index) || index != 1) {
        ml_print_test_summary("top_vector first-index-of duplicate first match", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_first_index_of(&vec, 1.0, &index) || index != 3) {
        ml_print_test_summary("top_vector first-index-of single match", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_first_index_of(&vec, 2.0, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 4.0 || vec.data[1] != 2.0 ||
        vec.data[2] != 2.0 || vec.data[3] != 1.0 ||
        vec.data[4] != 9.0) {
        ml_print_test_summary("top_vector first-index-of data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_first_index_of(&vec, 2.0, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector first-index-of object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    index = 123u;
    if (top_vector_first_index_of(&vec, 99.0, &index) || index != 123u) {
        ml_print_test_summary("top_vector first-index-of missing rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_first_index_of(&vec, 2.0, &index) || index != 123u) {
        ml_print_test_summary("top_vector first-index-of empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 99: first_index_of_tol
     */
    if (!top_vector_create(&vec, 3)) {
        ml_print_test_summary("top_vector first-index-of-tol create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 1.0004) ||
        !top_vector_set(&vec, 2, 1.0008)) {
        ml_print_test_summary("top_vector first-index-of-tol setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_first_index_of_tol(&vec, 1.0005, 0.0002, &index) || index != 1) {
        ml_print_test_summary("top_vector first-index-of-tol match", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_first_index_of_tol(&vec, 1.0005, 0.0002,
                                      (size_t*)&vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 1.0 || vec.data[1] != 1.0004 ||
        vec.data[2] != 1.0008) {
        ml_print_test_summary("top_vector first-index-of-tol data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_first_index_of_tol(&vec, 1.0005, 0.0002,
                                      (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 3u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector first-index-of-tol object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    index = 123u;
    if (top_vector_first_index_of_tol(&vec, 1.0005, 0.00001, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector first-index-of-tol no match", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_first_index_of_tol(&vec, 1.0, -1.0, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector first-index-of-tol negative tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_first_index_of_tol(&vec, 1.0, NAN, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector first-index-of-tol NaN tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = NAN;
    if (top_vector_first_index_of_tol(&vec, 1.0, 0.001, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector first-index-of-tol nonfinite rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_first_index_of_tol(&vec, 1.0, 0.001, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector first-index-of-tol empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 100: all_equal
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector all-equal create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_fill(&vec, 7.0)) {
        ml_print_test_summary("top_vector all-equal setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_all_equal(&vec)) {
        ml_print_test_summary("top_vector all-equal true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 8.0)) {
        ml_print_test_summary("top_vector all-equal mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_all_equal(&vec)) {
        ml_print_test_summary("top_vector all-equal false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_all_equal(&vec)) {
        ml_print_test_summary("top_vector all-equal empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

        /*
     * Test 101: count_exact
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-exact create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 2.0) ||
        !top_vector_set(&vec, 1, 1.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 3.0) ||
        !top_vector_set(&vec, 4, 2.0)) {
        ml_print_test_summary("top_vector count-exact setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_count_exact(&vec, 2.0, &count_value) || count_value != 3) {
        ml_print_test_summary("top_vector count-exact", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_exact(&vec, 2.0, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 2.0 || vec.data[1] != 1.0 ||
        vec.data[2] != 2.0 || vec.data[3] != 3.0 ||
        vec.data[4] != 2.0) {
        ml_print_test_summary("top_vector count-exact data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_exact(&vec, 2.0, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-exact object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_exact(&vec, 2.0, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-exact empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 102: last_index_of
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector last-index-of create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 4.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 1.0) ||
        !top_vector_set(&vec, 4, 9.0)) {
        ml_print_test_summary("top_vector last-index-of setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_last_index_of(&vec, 2.0, &index) || index != 2) {
        ml_print_test_summary("top_vector last-index-of duplicate last match", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_last_index_of(&vec, 9.0, &index) || index != 4) {
        ml_print_test_summary("top_vector last-index-of single match", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_last_index_of(&vec, 2.0, (size_t*)&vec.data[3]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 4.0 || vec.data[1] != 2.0 ||
        vec.data[2] != 2.0 || vec.data[3] != 1.0 ||
        vec.data[4] != 9.0) {
        ml_print_test_summary("top_vector last-index-of data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_last_index_of(&vec, 2.0, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector last-index-of object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    index = 123u;
    if (top_vector_last_index_of(&vec, 99.0, &index) || index != 123u) {
        ml_print_test_summary("top_vector last-index-of missing rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_last_index_of(&vec, 2.0, &index) || index != 123u) {
        ml_print_test_summary("top_vector last-index-of empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 103: last_index_of_tol
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector last-index-of-tol create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0001) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 1.0004) ||
        !top_vector_set(&vec, 3, 1.0008)) {
        ml_print_test_summary("top_vector last-index-of-tol setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_last_index_of_tol(&vec, 1.0005, 0.0004, &index) || index != 3) {
        ml_print_test_summary("top_vector last-index-of-tol match", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_last_index_of_tol(&vec, 1.0005, 0.0004,
                                     (size_t*)&vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 1.0001 || vec.data[1] != 2.0 ||
        vec.data[2] != 1.0004 || vec.data[3] != 1.0008) {
        ml_print_test_summary("top_vector last-index-of-tol data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_last_index_of_tol(&vec, 1.0005, 0.0004,
                                     (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector last-index-of-tol object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    index = 123u;
    if (top_vector_last_index_of_tol(&vec, 1.0005, 0.00001, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector last-index-of-tol no match", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_last_index_of_tol(&vec, 1.0, -1.0, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector last-index-of-tol negative tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_last_index_of_tol(&vec, 1.0, NAN, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector last-index-of-tol NaN tol rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[2] = NAN;
    if (top_vector_last_index_of_tol(&vec, 1.0, 0.001, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector last-index-of-tol nonfinite rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_last_index_of_tol(&vec, 1.0, 0.001, &index) ||
        index != 123u) {
        ml_print_test_summary("top_vector last-index-of-tol empty rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 104: any_duplicates_exact
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector duplicates create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 7.0) ||
        !top_vector_set(&vec, 1, 8.0) ||
        !top_vector_set(&vec, 2, 7.0) ||
        !top_vector_set(&vec, 3, 9.0)) {
        ml_print_test_summary("top_vector duplicates setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_any_duplicates_exact(&vec)) {
        ml_print_test_summary("top_vector duplicates true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 10.0)) {
        ml_print_test_summary("top_vector duplicates mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_any_duplicates_exact(&vec)) {
        ml_print_test_summary("top_vector duplicates false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_any_duplicates_exact(&vec)) {
        ml_print_test_summary("top_vector duplicates empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 105: all_unique_exact
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector all-unique create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector all-unique setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_all_unique_exact(&vec)) {
        ml_print_test_summary("top_vector all-unique true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 3, 2.0)) {
        ml_print_test_summary("top_vector all-unique mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_all_unique_exact(&vec)) {
        ml_print_test_summary("top_vector all-unique false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_all_unique_exact(&vec)) {
        ml_print_test_summary("top_vector all-unique empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

        /*
     * Test 106: is_sorted_nonincreasing
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector sorted-nonincreasing create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 5.0) ||
        !top_vector_set(&vec, 1, 4.0) ||
        !top_vector_set(&vec, 2, 4.0) ||
        !top_vector_set(&vec, 3, 1.0)) {
        ml_print_test_summary("top_vector sorted-nonincreasing setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_sorted_nonincreasing(&vec)) {
        ml_print_test_summary("top_vector sorted-nonincreasing true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 6.0)) {
        ml_print_test_summary("top_vector sorted-nonincreasing mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_sorted_nonincreasing(&vec)) {
        ml_print_test_summary("top_vector sorted-nonincreasing false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_is_sorted_nonincreasing(&vec)) {
        ml_print_test_summary("top_vector sorted-nonincreasing empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 107: is_strictly_increasing
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector strictly-increasing create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector strictly-increasing setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_strictly_increasing(&vec)) {
        ml_print_test_summary("top_vector strictly-increasing true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 2.0)) {
        ml_print_test_summary("top_vector strictly-increasing mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_strictly_increasing(&vec)) {
        ml_print_test_summary("top_vector strictly-increasing false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_is_strictly_increasing(&vec)) {
        ml_print_test_summary("top_vector strictly-increasing empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 108: is_strictly_decreasing
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector strictly-decreasing create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 4.0) ||
        !top_vector_set(&vec, 1, 3.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 1.0)) {
        ml_print_test_summary("top_vector strictly-decreasing setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_strictly_decreasing(&vec)) {
        ml_print_test_summary("top_vector strictly-decreasing true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 3.0)) {
        ml_print_test_summary("top_vector strictly-decreasing mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_strictly_decreasing(&vec)) {
        ml_print_test_summary("top_vector strictly-decreasing false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_is_strictly_decreasing(&vec)) {
        ml_print_test_summary("top_vector strictly-decreasing empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 109: is_monotonic
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector monotonic create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector monotonic increasing setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_monotonic(&vec)) {
        ml_print_test_summary("top_vector monotonic nondecreasing case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 4.0) ||
        !top_vector_set(&vec, 1, 3.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 1.0)) {
        ml_print_test_summary("top_vector monotonic decreasing setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_is_monotonic(&vec)) {
        ml_print_test_summary("top_vector monotonic nonincreasing case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 3.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector monotonic false setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_is_monotonic(&vec)) {
        ml_print_test_summary("top_vector monotonic false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_is_monotonic(&vec)) {
        ml_print_test_summary("top_vector monotonic empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 110: has_adjacent_equal
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector adjacent-equal create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 2.0) ||
        !top_vector_set(&vec, 3, 3.0)) {
        ml_print_test_summary("top_vector adjacent-equal setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_has_adjacent_equal(&vec)) {
        ml_print_test_summary("top_vector adjacent-equal true case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 2, 4.0)) {
        ml_print_test_summary("top_vector adjacent-equal mutate", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_has_adjacent_equal(&vec)) {
        ml_print_test_summary("top_vector adjacent-equal false case", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (top_vector_has_adjacent_equal(&vec)) {
        ml_print_test_summary("top_vector adjacent-equal empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 111: count_nan
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector count-nan create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector count-nan setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = NAN;
    vec.data[3] = NAN;

    if (!top_vector_count_nan(&vec, &count_value) || count_value != 2) {
        ml_print_test_summary("top_vector count-nan", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_nan(&vec, (size_t*)&vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 1.0 || !isnan(vec.data[1]) ||
        vec.data[2] != 3.0 || !isnan(vec.data[3])) {
        ml_print_test_summary("top_vector count-nan data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_nan(&vec, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-nan object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_nan(&vec, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-nan empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 112: count_inf
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector count-inf create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector count-inf setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[0] = INFINITY;
    vec.data[2] = -INFINITY;

    if (!top_vector_count_inf(&vec, &count_value) || count_value != 2) {
        ml_print_test_summary("top_vector count-inf", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_inf(&vec, (size_t*)&vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != INFINITY || vec.data[1] != 2.0 ||
        vec.data[2] != -INFINITY || vec.data[3] != 4.0) {
        ml_print_test_summary("top_vector count-inf data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_inf(&vec, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 4u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-inf object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_inf(&vec, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-inf empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 113: count_nonfinite
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector count-nonfinite create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0) ||
        !top_vector_set(&vec, 4, 5.0)) {
        ml_print_test_summary("top_vector count-nonfinite setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = NAN;
    vec.data[3] = INFINITY;
    vec.data[4] = -INFINITY;

    if (!top_vector_count_nonfinite(&vec, &count_value) || count_value != 3) {
        ml_print_test_summary("top_vector count-nonfinite", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_count_nonfinite(&vec, (size_t*)&vec.data[2]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 1.0 || !isnan(vec.data[1]) ||
        vec.data[2] != 3.0 || vec.data[3] != INFINITY ||
        vec.data[4] != -INFINITY) {
        ml_print_test_summary("top_vector count-nonfinite data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_count_nonfinite(&vec, (size_t*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 5u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector count-nonfinite object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    if (!top_vector_count_nonfinite(&vec, &count_value) || count_value != 0) {
        ml_print_test_summary("top_vector count-nonfinite empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 114: replace_nan_inplace
     */
    if (!top_vector_create(&vec, 4)) {
        ml_print_test_summary("top_vector replace-nan create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0)) {
        ml_print_test_summary("top_vector replace-nan setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[1] = NAN;
    vec.data[3] = NAN;

    if (!top_vector_replace_nan_inplace(&vec, -7.0)) {
        ml_print_test_summary("top_vector replace-nan", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 1.0) {
        ml_print_test_summary("top_vector replace-nan index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != -7.0) {
        ml_print_test_summary("top_vector replace-nan index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 3.0) {
        ml_print_test_summary("top_vector replace-nan index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != -7.0) {
        ml_print_test_summary("top_vector replace-nan index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_replace_nan_inplace(&vec, NAN)) {
        ml_print_test_summary("top_vector replace-nan nonfinite replacement rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    /*
     * Test 115: replace_nonfinite_inplace
     */
    if (!top_vector_create(&vec, 5)) {
        ml_print_test_summary("top_vector replace-nonfinite create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1.0) ||
        !top_vector_set(&vec, 1, 2.0) ||
        !top_vector_set(&vec, 2, 3.0) ||
        !top_vector_set(&vec, 3, 4.0) ||
        !top_vector_set(&vec, 4, 5.0)) {
        ml_print_test_summary("top_vector replace-nonfinite setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    vec.data[0] = NAN;
    vec.data[2] = INFINITY;
    vec.data[4] = -INFINITY;

    if (!top_vector_replace_nonfinite_inplace(&vec, 0.0)) {
        ml_print_test_summary("top_vector replace-nonfinite", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 0, &value) || value != 0.0) {
        ml_print_test_summary("top_vector replace-nonfinite index 0", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 1, &value) || value != 2.0) {
        ml_print_test_summary("top_vector replace-nonfinite index 1", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 2, &value) || value != 0.0) {
        ml_print_test_summary("top_vector replace-nonfinite index 2", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 3, &value) || value != 4.0) {
        ml_print_test_summary("top_vector replace-nonfinite index 3", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_get(&vec, 4, &value) || value != 0.0) {
        ml_print_test_summary("top_vector replace-nonfinite index 4", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_all_finite(&vec)) {
        ml_print_test_summary("top_vector replace-nonfinite all-finite check", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_replace_nonfinite_inplace(&vec, INFINITY)) {
        ml_print_test_summary("top_vector replace-nonfinite nonfinite replacement rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);


    /*
     * Test 116: l2_norm_squared
     */
    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector l2-norm-squared create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0) ||
        !top_vector_set(&vec, 1, 4.0)) {
        ml_print_test_summary("top_vector l2-norm-squared setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_l2_norm_squared(&vec, &value) || value != 25.0) {
        ml_print_test_summary("top_vector l2-norm-squared", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_l2_norm_squared(&vec, &vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 3.0 || vec.data[1] != 4.0) {
        ml_print_test_summary("top_vector l2-norm-squared data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_l2_norm_squared(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 2u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector l2-norm-squared object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (!top_vector_l2_norm_squared(&vec, &value) || value != 0.0) {
        ml_print_test_summary("top_vector l2-norm-squared empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 117: l2_norm
     */
    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector l2-norm create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 3.0) ||
        !top_vector_set(&vec, 1, 4.0)) {
        ml_print_test_summary("top_vector l2-norm setup", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_l2_norm(&vec, &value) || value != 5.0) {
        ml_print_test_summary("top_vector l2-norm", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    original_data = vec.data;
    if (top_vector_l2_norm(&vec, &vec.data[1]) ||
        !top_vector_is_valid(&vec) || vec.data != original_data ||
        vec.data[0] != 3.0 || vec.data[1] != 4.0) {
        ml_print_test_summary("top_vector l2-norm data-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (top_vector_l2_norm(&vec, (double*)&vec) ||
        !top_vector_is_valid(&vec) || vec.length != 2u ||
        vec.data != original_data) {
        ml_print_test_summary("top_vector l2-norm object-output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e200) ||
        !top_vector_set(&vec, 1, 0.0) ||
        !top_vector_l2_norm(&vec, &value) || value != 1e200) {
        ml_print_test_summary("top_vector l2-norm avoids squaring overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);

    top_vector_set_empty(&vec);
    value = 123.0;
    if (!top_vector_l2_norm(&vec, &value) || value != 0.0) {
        ml_print_test_summary("top_vector l2-norm empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 118: distance_squared
     */
    if (!top_vector_create(&src, 2)) {
        ml_print_test_summary("top_vector distance-squared src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 2)) {
        ml_print_test_summary("top_vector distance-squared dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) || !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&dst, 0, 4.0) || !top_vector_set(&dst, 1, 6.0)) {
        ml_print_test_summary("top_vector distance-squared setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_distance_squared(&src, &dst, &value) || value != 25.0) {
        ml_print_test_summary("top_vector distance-squared", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_src_data = src.data;
    original_dst_data = dst.data;
    if (top_vector_distance_squared(&src, &dst, &src.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 ||
        dst.data[0] != 4.0 || dst.data[1] != 6.0) {
        ml_print_test_summary("top_vector distance-squared first-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_distance_squared(&src, &dst, &dst.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[1] != 2.0 || dst.data[1] != 6.0) {
        ml_print_test_summary("top_vector distance-squared second-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_distance_squared(&src, &dst, (double*)&src) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 2u || dst.length != 2u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector distance-squared first-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_distance_squared(&src, &dst, (double*)&dst) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 2u || dst.length != 2u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector distance-squared second-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    top_vector_set_empty(&src);
    top_vector_set_empty(&dst);
    value = 123.0;
    if (!top_vector_distance_squared(&src, &dst, &value) || value != 0.0) {
        ml_print_test_summary("top_vector distance-squared empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 119: distance_l2
     */
    if (!top_vector_create(&src, 2)) {
        ml_print_test_summary("top_vector distance-l2 src create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_create(&dst, 2)) {
        ml_print_test_summary("top_vector distance-l2 dst create", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1.0) || !top_vector_set(&src, 1, 2.0) ||
        !top_vector_set(&dst, 0, 4.0) || !top_vector_set(&dst, 1, 6.0)) {
        ml_print_test_summary("top_vector distance-l2 setup", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_distance_l2(&src, &dst, &value) || value != 5.0) {
        ml_print_test_summary("top_vector distance-l2", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    original_src_data = src.data;
    original_dst_data = dst.data;
    if (top_vector_distance_l2(&src, &dst, &src.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[0] != 1.0 || src.data[1] != 2.0 ||
        dst.data[0] != 4.0 || dst.data[1] != 6.0) {
        ml_print_test_summary("top_vector distance-l2 first-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_distance_l2(&src, &dst, &dst.data[1]) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.data != original_src_data || dst.data != original_dst_data ||
        src.data[1] != 2.0 || dst.data[1] != 6.0) {
        ml_print_test_summary("top_vector distance-l2 second-data output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_distance_l2(&src, &dst, (double*)&src) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 2u || dst.length != 2u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector distance-l2 first-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (top_vector_distance_l2(&src, &dst, (double*)&dst) ||
        !top_vector_is_valid(&src) || !top_vector_is_valid(&dst) ||
        src.length != 2u || dst.length != 2u ||
        src.data != original_src_data || dst.data != original_dst_data) {
        ml_print_test_summary("top_vector distance-l2 second-object output rejection", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&src, 0, 1e200) ||
        !top_vector_set(&src, 1, 0.0) ||
        !top_vector_set(&dst, 0, 0.0) ||
        !top_vector_set(&dst, 1, 0.0) ||
        !top_vector_distance_l2(&src, &dst, &value) || value != 1e200) {
        ml_print_test_summary("top_vector distance-l2 avoids squaring overflow", ML_STATUS_ERROR);
        top_vector_destroy(&src);
        top_vector_destroy(&dst);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&src);
    top_vector_destroy(&dst);

    top_vector_set_empty(&src);
    top_vector_set_empty(&dst);
    value = 123.0;
    if (!top_vector_distance_l2(&src, &dst, &value) || value != 0.0) {
        ml_print_test_summary("top_vector distance-l2 empty", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 120: normalize_l2_inplace
     */
    if (!top_vector_create(&vec, 2)) {
        ml_print_test_summary("top_vector normalize-l2 create", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_set(&vec, 0, 1e308) ||
        !top_vector_set(&vec, 1, 1e308) ||
        !top_vector_normalize_l2_inplace(&vec) ||
        !isfinite(vec.data[0]) || !isfinite(vec.data[1]) ||
        fabs(vec.data[0] - (1.0 / sqrt(2.0))) > 1e-12 ||
        fabs(vec.data[1] - (1.0 / sqrt(2.0))) > 1e-12) {
        ml_print_test_summary("top_vector normalize-l2 avoids finite norm overflow", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    if (!top_vector_zero(&vec) || top_vector_normalize_l2_inplace(&vec) ||
        vec.data[0] != 0.0 || vec.data[1] != 0.0) {
        ml_print_test_summary("top_vector normalize-l2 zero rejection", ML_STATUS_ERROR);
        top_vector_destroy(&vec);
        return ML_STATUS_ERROR;
    }

    top_vector_destroy(&vec);


    ml_print_test_summary("top_vector tests", ML_STATUS_OK);
    return ML_STATUS_OK;

}
