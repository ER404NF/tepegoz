#include <stdint.h>
#include <stdio.h>

#include "ml_rng.h"
#include "ml_rng_test.h"
#include "ml_console.h"

ml_status ml_run_rng_test(void) {
    ml_rng rng_a;
    ml_rng rng_b;
    uint32_t value_a;
    uint32_t value_b;
    uint32_t remembered_seed;
    uint32_t state_before;
    uint32_t buffer[4];
    double unit_value;
    union {
        ml_rng rng;
        double output;
    } unit_alias;
    union {
        ml_rng rng;
        uint32_t output[3];
    } fill_alias;

    ml_print_separator();
    printf("Running ml_rng tests...\n");
    ml_print_separator();

    /*
     * Test 1: reset gives deterministic clean state
     */
    ml_rng_reset(&rng_a);

    if (rng_a.state != 0u ||
        rng_a.initial_seed != 0u ||
        rng_a.is_seeded != 0) {
        ml_print_test_summary("ml_rng reset contract", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 2: explicit seed works and initial seed is remembered
     */
    if (!ml_rng_seed(&rng_a, 123u)) {
        ml_print_test_summary("ml_rng seed", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!rng_a.is_seeded) {
        ml_print_test_summary("ml_rng seeded state", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_get_initial_seed(&rng_a, &remembered_seed) || remembered_seed != 123u) {
        ml_print_test_summary("ml_rng remembered seed", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    state_before = rng_a.state;
    if (ml_rng_get_initial_seed(&rng_a, &rng_a.state) || rng_a.state != state_before) {
        ml_print_test_summary("ml_rng remembered seed rejects state alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_rng_next_u32(&rng_a, &rng_a.initial_seed) ||
        rng_a.state != state_before || rng_a.initial_seed != 123u) {
        ml_print_test_summary("ml_rng next_u32 rejects metadata alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 3: first known-answer outputs match expected deterministic sequence
     */
    if (!ml_rng_next_u32(&rng_a, &value_a) || value_a != 31682556u) {
        ml_print_test_summary("ml_rng known-answer output 1", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_next_u32(&rng_a, &value_a) || value_a != 4018661298u) {
        ml_print_test_summary("ml_rng known-answer output 2", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_next_u32(&rng_a, &value_a) || value_a != 2101636938u) {
        ml_print_test_summary("ml_rng known-answer output 3", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 4: same seed gives same sequence
     */
    ml_rng_reset(&rng_a);
    ml_rng_reset(&rng_b);

    if (!ml_rng_seed(&rng_a, 999u) || !ml_rng_seed(&rng_b, 999u)) {
        ml_print_test_summary("ml_rng reproducibility seed setup", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_next_u32(&rng_a, &value_a) || !ml_rng_next_u32(&rng_b, &value_b) || value_a != value_b) {
        ml_print_test_summary("ml_rng reproducibility output 1", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_next_u32(&rng_a, &value_a) || !ml_rng_next_u32(&rng_b, &value_b) || value_a != value_b) {
        ml_print_test_summary("ml_rng reproducibility output 2", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_next_u32(&rng_a, &value_a) || !ml_rng_next_u32(&rng_b, &value_b) || value_a != value_b) {
        ml_print_test_summary("ml_rng reproducibility output 3", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 5: unit float generation stays within [0, 1)
     */
    ml_rng_reset(&rng_a);

    if (!ml_rng_seed(&rng_a, 321u)) {
        ml_print_test_summary("ml_rng unit seed setup", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_next_unit_f64(&rng_a, &unit_value)) {
        ml_print_test_summary("ml_rng next_unit_f64", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (unit_value < 0.0 || unit_value >= 1.0) {
        ml_print_test_summary("ml_rng unit interval bounds", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_rng_reset(&unit_alias.rng);
    if (!ml_rng_seed(&unit_alias.rng, 321u)) {
        ml_print_test_summary("ml_rng unit alias seed setup", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    state_before = unit_alias.rng.state;
    if (ml_rng_next_unit_f64(&unit_alias.rng, &unit_alias.output) ||
        unit_alias.rng.state != state_before ||
        unit_alias.rng.initial_seed != 321u || unit_alias.rng.is_seeded != 1) {
        ml_print_test_summary("ml_rng next_unit_f64 rejects state alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /* This seed's first xorshift output is UINT32_MAX. Dividing by
     * UINT32_MAX would incorrectly produce the excluded endpoint 1.0. */
    ml_rng_reset(&rng_a);
    if (!ml_rng_seed(&rng_a, 1584200935u) ||
        !ml_rng_next_unit_f64(&rng_a, &unit_value) ||
        unit_value < 0.999999999 || unit_value >= 1.0) {
        ml_print_test_summary("ml_rng unit interval excludes one", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 6: fill_u32 fills deterministic output
     */
    ml_rng_reset(&rng_a);

    if (!ml_rng_seed(&rng_a, 123u)) {
        ml_print_test_summary("ml_rng fill seed setup", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_fill_u32(&rng_a, buffer, 4)) {
        ml_print_test_summary("ml_rng fill_u32", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (buffer[0] != 31682556u ||
        buffer[1] != 4018661298u ||
        buffer[2] != 2101636938u ||
        buffer[3] != 3842487452u) {
        ml_print_test_summary("ml_rng fill_u32 deterministic sequence", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_rng_reset(&fill_alias.rng);
    if (!ml_rng_seed(&fill_alias.rng, 123u)) {
        ml_print_test_summary("ml_rng fill alias seed setup", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    state_before = fill_alias.rng.state;
    if (ml_rng_fill_u32(&fill_alias.rng, fill_alias.output, 3u) ||
        fill_alias.rng.state != state_before ||
        fill_alias.rng.initial_seed != 123u || fill_alias.rng.is_seeded != 1) {
        ml_print_test_summary("ml_rng fill_u32 rejects state alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    state_before = rng_a.state;
    if (ml_rng_fill_u32(&rng_a, buffer, ((size_t)-1) / sizeof(buffer[0]) + 1u) ||
        rng_a.state != state_before || buffer[0] != 31682556u) {
        ml_print_test_summary("ml_rng fill_u32 rejects byte overflow", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 7: zero seed is remapped but still deterministic
     */
    ml_rng_reset(&rng_a);

    if (!ml_rng_seed(&rng_a, 0u)) {
        ml_print_test_summary("ml_rng zero seed", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_get_initial_seed(&rng_a, &remembered_seed) || remembered_seed == 0u) {
        ml_print_test_summary("ml_rng zero seed remap", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 8: invalid calls are rejected
     */
    ml_rng_reset(&rng_a);

    if (ml_rng_next_u32(&rng_a, &value_a)) {
        ml_print_test_summary("ml_rng next_u32 before seed rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_rng_next_unit_f64(&rng_a, &unit_value)) {
        ml_print_test_summary("ml_rng next_unit_f64 before seed rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_rng_fill_u32(&rng_a, buffer, 4)) {
        ml_print_test_summary("ml_rng fill_u32 before seed rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_rng_get_initial_seed(&rng_a, &remembered_seed)) {
        ml_print_test_summary("ml_rng get_initial_seed before seed rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /* A forged seeded flag with zero xorshift state must not enter the
     * absorbing all-zero sequence or modify caller outputs. */
    rng_a.state = 0u;
    rng_a.initial_seed = 123u;
    rng_a.is_seeded = 1;
    value_a = 77u;
    unit_value = 0.5;
    buffer[0] = 11u;
    buffer[1] = 22u;
    if (ml_rng_next_u32(&rng_a, &value_a) || value_a != 77u ||
        ml_rng_next_unit_f64(&rng_a, &unit_value) || unit_value != 0.5 ||
        ml_rng_fill_u32(&rng_a, buffer, 2) || buffer[0] != 11u || buffer[1] != 22u ||
        ml_rng_get_initial_seed(&rng_a, &remembered_seed)) {
        ml_print_test_summary("ml_rng malformed zero-state rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    rng_a.state = 123u;
    rng_a.initial_seed = 123u;
    rng_a.is_seeded = 2;
    if (ml_rng_next_u32(&rng_a, &value_a)) {
        ml_print_test_summary("ml_rng malformed seeded-flag rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("ml_rng tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
