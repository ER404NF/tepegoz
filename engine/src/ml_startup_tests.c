

#include <stddef.h>

#include "ml_startup_tests.h"
#include "ml_smoke_test.h"
#include "ml_console.h"
#include "ml_milestone_gate.h"
#include "top_vector_test.h"
#include "top_matrix_test.h"
#include "ml_timer_test.h"
#include "ml_rng_test.h"
#include "ml_cli_test.h"
#include "top_dataset_test.h"
#include "top_tensor_test.h"
#include "ml_model_test.h"
#include "ml_train_test.h"
#include "ml_infer_test.h"
#include "ml_transformer_test.h"
#include "ml_transformer_runtime_test.h"

ml_status ml_run_startup_test_suite(void) {
    int tests_run = 0;
    int tests_passed = 0;
    int tests_failed = 0;

    const ml_status engine_smoke_status = ml_run_engine_smoke_test();
    const ml_status negative_lifecycle_status = ml_run_engine_negative_lifecycle_test();
    const ml_status reinitialization_status = ml_run_engine_reinitialization_test();
    const ml_status double_shutdown_status = ml_run_engine_double_shutdown_test();
    const ml_status double_initialization_status = ml_run_engine_double_initialization_test();
    const ml_status shutdown_without_init_status = ml_run_engine_shutdown_without_init_test();
    const ml_status banner_safety_status = ml_run_engine_banner_safety_test();
    const ml_status identity_status = ml_run_engine_identity_test();
    const ml_status reset_contract_status = ml_run_engine_reset_contract_test();
    const ml_status timer_status = ml_run_timer_test();
    const ml_status rng_status = ml_run_rng_test();
    const ml_status cli_status = ml_run_cli_tests();
    const ml_status dataset_status = top_run_dataset_tests();
    const ml_status tensor_status = top_run_tensor_tests();
    const ml_status transformer_foundation_status = top_run_transformer_foundation_tests();
    const ml_status transformer_lifecycle_status = ml_run_transformer_lifecycle_tests();
    const ml_status transformer_workspace_status = ml_run_transformer_workspace_tests();
    const ml_status transformer_block_status = ml_run_transformer_block_forward_tests();
    const ml_status transformer_forward_status = ml_run_transformer_model_forward_tests();
    const ml_status transformer_backward_status = ml_run_transformer_backward_tests();
    const ml_status transformer_training_status = ml_run_transformer_training_tests();
    const ml_status transformer_checkpoint_status = ml_run_transformer_checkpoint_tests();
    const ml_status transformer_inference_status = ml_run_transformer_inference_tests();
    const ml_status vector_status = top_run_vector_tests();
    const ml_status matrix_status = top_run_matrix_tests();
    const ml_status model_status = ml_run_model_tests();
    const ml_status train_status = ml_run_train_tests();
    const ml_status infer_status = ml_run_infer_tests();

    const ml_status all_statuses[] = {
        engine_smoke_status,
        negative_lifecycle_status,
        reinitialization_status,
        double_shutdown_status,
        double_initialization_status,
        shutdown_without_init_status,
        banner_safety_status,
        identity_status,
        reset_contract_status,
        timer_status,
        rng_status,
        cli_status,
        dataset_status,
        tensor_status,
        transformer_foundation_status,
        transformer_lifecycle_status,
        transformer_workspace_status,
        transformer_block_status,
        transformer_forward_status,
        transformer_backward_status,
        transformer_training_status,
        transformer_checkpoint_status,
        transformer_inference_status,
        vector_status,
        matrix_status,
        model_status,
        train_status,
        infer_status
    };

    size_t i;
    const size_t total = sizeof(all_statuses) / sizeof(all_statuses[0]);
    int baseline_failures;
    int tr3_baseline_failures;
    ml_status baseline_status;
    ml_status tr3_baseline_status;

    for (i = 0; i < total; ++i) {
        tests_run++;
        if (all_statuses[i] == ML_STATUS_OK) {
            tests_passed++;
        } else {
            tests_failed++;
        }
    }

    ml_print_kv_int("Startup tests run", tests_run);
    ml_print_kv_int("Startup tests passed", tests_passed);
    ml_print_kv_int("Startup tests failed", tests_failed);

    /*
     * Each transformer gate must see the preserved baseline, not its own suite
     * or a later milestone's suite. TR1's baseline therefore excludes both
     * transformer suites; TR3's baseline excludes only TR3 itself, so a TR1
     * regression still fails TR3.
     */
    tr3_baseline_failures = tests_failed;
    if (transformer_workspace_status != ML_STATUS_OK) {
        tr3_baseline_failures--;
    }
    if (transformer_block_status != ML_STATUS_OK) {
        tr3_baseline_failures--;
    }
    if (transformer_forward_status != ML_STATUS_OK) {
        tr3_baseline_failures--;
    }
    if (transformer_backward_status != ML_STATUS_OK) {
        tr3_baseline_failures--;
    }
    if (transformer_training_status != ML_STATUS_OK) {
        tr3_baseline_failures--;
    }
    if (transformer_checkpoint_status != ML_STATUS_OK) {
        tr3_baseline_failures--;
    }
    if (transformer_inference_status != ML_STATUS_OK) {
        tr3_baseline_failures--;
    }
    if (transformer_lifecycle_status != ML_STATUS_OK) {
        tr3_baseline_failures--;
    }
    tr3_baseline_status = tr3_baseline_failures == 0 ? ML_STATUS_OK : ML_STATUS_ERROR;

    baseline_failures = tr3_baseline_failures;
    if (transformer_foundation_status != ML_STATUS_OK) {
        baseline_failures--;
    }
    baseline_status = baseline_failures == 0 ? ML_STATUS_OK : ML_STATUS_ERROR;

    if (tests_failed == 0) {
        ml_print_test_summary("All startup tests", ML_STATUS_OK);
    } else {
        ml_print_test_summary("All startup tests", ML_STATUS_ERROR);
    }

    /*
     * Print every milestone from its own real status even when another suite
     * fails. Keeping gates behind the all-pass branch made FINAL RESULT: FAIL
     * unreachable and hid which completed baseline remained healthy.
     */
    ml_print_ms1_completion_gate(
        engine_smoke_status,
        identity_status,
        negative_lifecycle_status,
        reinitialization_status,
        double_shutdown_status,
        double_initialization_status,
        shutdown_without_init_status,
        banner_safety_status,
        reset_contract_status);

    ml_print_ms2_completion_gate(cli_status, timer_status, rng_status);

    ml_print_ms3_data_completion_gate(dataset_status);

    ml_print_ms4_completion_gate(tensor_status);

    ml_print_ms5_completion_gate(model_status);

    ml_print_ms6_completion_gate(train_status);

    ml_print_ms7_completion_gate(infer_status);

    ml_print_tr1_completion_gate(transformer_foundation_status, baseline_status);

    ml_print_tr3_completion_gate(transformer_lifecycle_status,
                                 transformer_workspace_status,
                                 transformer_block_status,
                                 transformer_forward_status,
                                 transformer_backward_status,
                                 transformer_training_status,
                                 transformer_checkpoint_status,
                                 transformer_inference_status,
                                 tr3_baseline_status);

    ml_print_tr10_completion_gate(transformer_lifecycle_status,
                                  transformer_workspace_status,
                                  transformer_block_status,
                                  transformer_forward_status,
                                  transformer_backward_status,
                                  transformer_training_status,
                                  transformer_checkpoint_status,
                                  transformer_inference_status,
                                  tr3_baseline_status);

    return tests_failed == 0 ? ML_STATUS_OK : ML_STATUS_ERROR;
}
