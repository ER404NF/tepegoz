#ifndef ML_MILESTONE_GATE_H
#define ML_MILESTONE_GATE_H

#include "ml_status.h"

/*
 * Prints the final MS1 completion gate report.
 * Each line is derived from the real status of the corresponding test in
 * ml_startup_tests.c, not a hardcoded literal.
 */
void ml_print_ms1_completion_gate(
    ml_status engine_smoke_status,
    ml_status identity_status,
    ml_status negative_lifecycle_status,
    ml_status reinitialization_status,
    ml_status double_shutdown_status,
    ml_status double_initialization_status,
    ml_status shutdown_without_init_status,
    ml_status banner_safety_status,
    ml_status reset_contract_status);

/*
 * Prints the final MS2 completion gate report.
 */
void ml_print_ms2_completion_gate(
    ml_status cli_status,
    ml_status timer_status,
    ml_status rng_status);

/*
 * Prints the final MS3 completion gate report.
 * self_test_status is the runner's engine self-test result.
 */
void ml_print_ms3_completion_gate(ml_status self_test_status);

/*
 * Prints the final MS3-DATA completion gate report.
 * dataset_status is the result of top_run_dataset_tests().
 */
void ml_print_ms3_data_completion_gate(ml_status dataset_status);

/*
 * Prints the final MS4 completion gate report.
 * tensor_status is the result of top_run_tensor_tests().
 */
void ml_print_ms4_completion_gate(ml_status tensor_status);

/*
 * Prints the final MS5 completion gate report.
 * model_status is the result of ml_run_model_tests().
 */
void ml_print_ms5_completion_gate(ml_status model_status);

/*
 * Prints the final MS6 completion gate report.
 * train_status is the result of ml_run_train_tests().
 */
void ml_print_ms6_completion_gate(ml_status train_status);

/*
 * Prints the final MS7 completion gate report.
 * infer_status is the result of ml_run_infer_tests().
 */
void ml_print_ms7_completion_gate(ml_status infer_status);

/*
 * Prints the transformer-foundation TR1 completion gate.
 * transformer_foundation_status is the result of
 * top_run_transformer_foundation_tests(); baseline_status is the aggregate
 * status of the preserved MS1-MS7 dependency suites.
 */
void ml_print_tr1_completion_gate(ml_status transformer_foundation_status,
                                  ml_status baseline_status);

/*
 * Prints the TR3 end-to-end transformer gate. The aggregate passes only when
 * every TR3-A through TR3-H suite, the live footprint queries, and the full
 * MS1-MS7/TR1 regression baseline pass together.
 * lifecycle_status is the result of ml_run_transformer_lifecycle_tests();
 * baseline_status is the aggregate status of every other startup suite
 * (MS1-MS7 and TR1). The parameter count and byte footprint lines come from
 * live ml_transformer_config_param_count/bytes calls.
 */
void ml_print_tr3_completion_gate(ml_status lifecycle_status,
                                  ml_status workspace_status,
                                  ml_status block_status,
                                  ml_status forward_status,
                                  ml_status backward_status,
                                  ml_status training_status,
                                  ml_status checkpoint_status,
                                  ml_status inference_status,
                                  ml_status baseline_status);

/*
 * Prints the TR10 multi-layer/multi-head completion gate. Each line is backed
 * by the focused transformer suite that owns the named contract. The gate
 * passes only when the preserved MS1-MS7/TR1 baseline and every TR10-bearing
 * transformer suite pass together; those suites also retain the TR3 checks.
 */
void ml_print_tr10_completion_gate(ml_status lifecycle_status,
                                   ml_status workspace_status,
                                   ml_status block_status,
                                   ml_status forward_status,
                                   ml_status backward_status,
                                   ml_status training_status,
                                   ml_status checkpoint_status,
                                   ml_status inference_status,
                                   ml_status baseline_status);

#endif
