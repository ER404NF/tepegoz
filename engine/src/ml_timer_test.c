#include <stdio.h>

#include "ml_timer.h"
#include "ml_milestone_gate.h"
#include "ml_console.h"

static void ml_timer_test_busy_work(void) {
    /* Unsigned on purpose: the running sum of 0..199999 exceeds INT_MAX, and
     * signed overflow is undefined behavior. Reproduced by a UBSan trap-mode
     * build (-fsanitize=undefined -fsanitize-undefined-trap-on-error), which
     * trapped here with SIGILL. Unsigned wraparound is defined and keeps the
     * loop as busy work. */
    volatile unsigned int sink = 0u;
    int i;

    for (i = 0; i < 200000; ++i) {
        sink += (unsigned int)i;
    }

    (void)sink;
}

ml_status ml_run_timer_test(void) {
    ml_timer timer;
    double elapsed_ms_1;
    double elapsed_ms_2;
    double elapsed_ms_3;

    ml_print_separator();
    printf("Running ml_timer tests...\n");
    ml_print_separator();

    /*
     * Test 1: reset gives deterministic clean state
     */
    ml_timer_reset(&timer);

    if (timer.start_ticks != 0 ||
        timer.end_ticks != 0 ||
        timer.ticks_per_second != 0 ||
        timer.has_started != 0 ||
        timer.has_stopped != 0) {
        ml_print_test_summary("ml_timer reset contract", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 2: start succeeds
     */
    if (!ml_timer_start(&timer)) {
        ml_print_test_summary("ml_timer start", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!timer.has_started || timer.has_stopped) {
        ml_print_test_summary("ml_timer start state", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 3: elapsed while running succeeds and is nonnegative
     */
    if (!ml_timer_elapsed_milliseconds(&timer, &elapsed_ms_1)) {
        ml_print_test_summary("ml_timer elapsed while running", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (elapsed_ms_1 < 0.0) {
        ml_print_test_summary("ml_timer elapsed nonnegative", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 4: elapsed should grow monotonically after work
     */
    ml_timer_test_busy_work();

    if (!ml_timer_elapsed_milliseconds(&timer, &elapsed_ms_2)) {
        ml_print_test_summary("ml_timer elapsed after busy work", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (elapsed_ms_2 < elapsed_ms_1) {
        ml_print_test_summary("ml_timer monotonic growth", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 5: stop succeeds
     */
    if (!ml_timer_stop(&timer)) {
        ml_print_test_summary("ml_timer stop", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (!timer.has_stopped) {
        ml_print_test_summary("ml_timer stop state", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 6: elapsed after stop is still valid and nonnegative
     */
    if (!ml_timer_elapsed_milliseconds(&timer, &elapsed_ms_3)) {
        ml_print_test_summary("ml_timer elapsed after stop", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (elapsed_ms_3 < 0.0) {
        ml_print_test_summary("ml_timer elapsed after stop nonnegative", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    /*
     * Test 7: invalid calls are rejected
     */
    ml_timer_reset(&timer);

    if (ml_timer_stop(&timer)) {
        ml_print_test_summary("ml_timer stop-before-start rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_timer_elapsed_milliseconds(&timer, &elapsed_ms_1)) {
        ml_print_test_summary("ml_timer elapsed-before-start rejection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("ml_timer tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
