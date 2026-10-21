#include <stdio.h>
#include "ml_smoke_test.h"
#include "ml_engine.h"
#include "ml_config.h"
#include "ml_build_info.h"
#include "ml_console.h"
#include "ml_validation.h"
#include "ml_require.h"

ml_status ml_run_engine_smoke_test(void) {
    const char* engine_name;
    const char* engine_version;
    const char* config_version;
    const char* build_date;
    const char* build_time;
    const char* compiler_name;

    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine smoke test...");

    status = ml_engine_init();
    if (status != ML_STATUS_OK) {
        ml_print_check_fail("Engine initialization", ml_status_to_string(status));
        goto finish;
    }

    ML_REQUIRE_OR_CLEANUP(
        ml_validate_condition("Engine initialized",
                              ml_engine_is_initialized(),
                              "yes",
                              "no"),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_CLEANUP(
        ml_validate_state_match("Engine state after initialization",
                                ml_engine_state_to_string(ML_ENGINE_STATE_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    engine_name = ml_config_engine_name();
    ML_REQUIRE_OR_CLEANUP(
        ml_validate_required_string("Engine name consistency check", engine_name),
        ML_STATUS_ERROR
    );

    engine_version = ml_engine_version();
    config_version = ml_config_engine_version();

    ML_REQUIRE_OR_CLEANUP(
        ml_validate_expected_actual_string_match("Version consistency check",
                                                 config_version,
                                                 engine_version),
        ML_STATUS_ERROR
    );

    build_date = ml_build_date();
    ML_REQUIRE_OR_CLEANUP(
        ml_validate_required_string("Build date consistency check", build_date),
        ML_STATUS_ERROR
    );

    build_time = ml_build_time();
    ML_REQUIRE_OR_CLEANUP(
        ml_validate_required_string("Build time consistency check", build_time),
        ML_STATUS_ERROR
    );

    compiler_name = ml_build_compiler();
    ML_REQUIRE_OR_CLEANUP(
        ml_validate_required_string("Compiler consistency check", compiler_name),
        ML_STATUS_ERROR
    );

    status = ml_engine_self_test();
    ML_REQUIRE_OR_CLEANUP(
        ml_validate_status_match("Engine self-test status check",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ml_engine_hello();
    ml_print_kv("Engine self-test status", ml_status_to_string(status));

    ml_engine_shutdown();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after shutdown",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;
    goto finish;

cleanup:
    ml_engine_shutdown();

finish:
    ml_print_test_summary("Smoke test", status);
    return status;
}

ml_status ml_run_engine_negative_lifecycle_test(void) {
    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine negative lifecycle test...");

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state before initialization",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_self_test();
    ml_print_kv("Self-test before initialization status",
                ml_status_to_string(status));

    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Pre-init self-test status check",
                                 ML_STATUS_INVALID_STATE,
                                 status),
        ML_STATUS_ERROR
    );

    status = ml_engine_init();
    if (status != ML_STATUS_OK) {
        ml_print_check_fail("Engine initialization", ml_status_to_string(status));
        goto finish;
    }

    ml_engine_shutdown();

    status = ml_engine_self_test();
    ml_print_kv("Post-shutdown self-test status",
                ml_status_to_string(status));

    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Post-shutdown self-test status check",
                                 ML_STATUS_INVALID_STATE,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_condition("Negative lifecycle behavior check",
                              status == ML_STATUS_INVALID_STATE,
                              "invalid-state rejection works",
                              "expected invalid-state rejection"),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;

finish:
    ml_print_test_summary("Negative lifecycle test", status);
    return status;
}

ml_status ml_run_engine_reinitialization_test(void) {
    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine reinitialization test...");

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Initial engine state before reinit test",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_init();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("First initialization status check",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after first initialization",
                                ml_engine_state_to_string(ML_ENGINE_STATE_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ml_engine_shutdown();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after first shutdown",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_init();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Reinitialization status check",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after reinitialization",
                                ml_engine_state_to_string(ML_ENGINE_STATE_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_self_test();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Self-test after reinitialization status check",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ml_engine_shutdown();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after final shutdown",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;

finish:
    ml_print_test_summary("Reinitialization test", status);
    return status;
}

ml_status ml_run_engine_double_shutdown_test(void) {
    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine double-shutdown test...");

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Initial engine state before double-shutdown test",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_init();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Initialization status before double shutdown",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ml_engine_shutdown();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after first shutdown",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ml_engine_shutdown();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after second shutdown",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_condition("Double-shutdown behavior check",
                              ml_engine_get_state() == ML_ENGINE_STATE_SHUTDOWN,
                              "engine remains in shutdown state",
                              "engine did not remain in shutdown state"),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;

finish:
    ml_print_test_summary("Double-shutdown test", status);
    return status;
}

ml_status ml_run_engine_double_initialization_test(void) {
    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine double-initialization test...");

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Initial engine state before double-initialization test",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_init();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("First initialization status check",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after first initialization",
                                ml_engine_state_to_string(ML_ENGINE_STATE_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_init();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Second initialization status check",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after second initialization",
                                ml_engine_state_to_string(ML_ENGINE_STATE_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_self_test();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Self-test after double initialization status check",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_condition("Double-initialization behavior check",
                              ml_engine_is_initialized(),
                              "engine remains initialized",
                              "engine did not remain initialized"),
        ML_STATUS_ERROR
    );

    ml_engine_shutdown();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after final shutdown",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;

finish:
    ml_print_test_summary("Double-initialization test", status);
    return status;
}

ml_status ml_run_engine_shutdown_without_init_test(void) {
    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine shutdown-without-init test...");

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Initial engine state before shutdown-without-init test",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ml_engine_shutdown();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after shutdown without initialization",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_self_test();
    ml_print_kv("Self-test after shutdown without initialization status",
                ml_status_to_string(status));

    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Shutdown-without-init self-test status check",
                                 ML_STATUS_INVALID_STATE,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_condition("Shutdown-without-init behavior check",
                              status == ML_STATUS_INVALID_STATE,
                              "invalid-state rejection works",
                              "expected invalid-state rejection"),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;

    finish:
        ml_print_test_summary("Shutdown-without-init test", status);
    return status;
}

ml_status ml_run_engine_banner_safety_test(void) {
    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine banner-safety test...");

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Initial engine state before banner-safety test",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ml_engine_hello();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after hello before initialization",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_init();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Initialization status for banner-safety test",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after initialization for banner-safety test",
                                ml_engine_state_to_string(ML_ENGINE_STATE_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ml_engine_shutdown();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after shutdown for banner-safety test",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ml_engine_hello();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after hello after shutdown",
                                ml_engine_state_to_string(ML_ENGINE_STATE_SHUTDOWN),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_condition("Banner safety behavior check",
                              ml_engine_get_state() == ML_ENGINE_STATE_SHUTDOWN,
                              "invalid hello calls do not corrupt engine state",
                              "invalid hello calls corrupted engine state"),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;

finish:
    ml_print_test_summary("Banner-safety test", status);
    return status;
}

ml_status ml_run_engine_identity_test(void) {
    const char* engine_name;
    const char* engine_version;
    const char* config_version;

    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine identity test...");

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Initial engine state before identity test",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    engine_name = ml_config_engine_name();
    ML_REQUIRE_OR_FINISH(
        ml_validate_required_string("Engine identity name check", engine_name),
        ML_STATUS_ERROR
    );

    engine_version = ml_engine_version();
    ML_REQUIRE_OR_FINISH(
        ml_validate_required_string("Engine identity version check", engine_version),
        ML_STATUS_ERROR
    );

    config_version = ml_config_engine_version();
    ML_REQUIRE_OR_FINISH(
        ml_validate_required_string("Config identity version check", config_version),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_expected_actual_string_match("Engine/config identity version match",
                                                 config_version,
                                                 engine_version),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_condition("Engine identity behavior check",
                              engine_name[0] != '\0' && engine_version[0] != '\0',
                              "engine identity fields are valid",
                              "engine identity fields are invalid"),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;

    finish:
        ml_print_test_summary("Engine identity test", status);
    return status;
}

ml_status ml_run_engine_reset_contract_test(void) {
    ml_status status = ML_STATUS_OK;

    ml_print_test_header("Running engine reset-contract test...");

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after reset from clean state",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_init();
    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Initialization status before reset-contract check",
                                 ML_STATUS_OK,
                                 status),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after initialization before reset",
                                ml_engine_state_to_string(ML_ENGINE_STATE_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after reset from initialized state",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    status = ml_engine_self_test();
    ml_print_kv("Self-test after reset status", ml_status_to_string(status));

    ML_REQUIRE_OR_FINISH(
        ml_validate_status_match("Self-test after reset status check",
                                 ML_STATUS_INVALID_STATE,
                                 status),
        ML_STATUS_ERROR
    );

    ml_engine_shutdown();

    ml_engine_reset_for_tests();

    ML_REQUIRE_OR_FINISH(
        ml_validate_state_match("Engine state after reset from shutdown state",
                                ml_engine_state_to_string(ML_ENGINE_STATE_NOT_INITIALIZED),
                                ml_engine_state_to_string(ml_engine_get_state())),
        ML_STATUS_ERROR
    );

    ML_REQUIRE_OR_FINISH(
        ml_validate_condition("Reset contract behavior check",
                              ml_engine_get_state() == ML_ENGINE_STATE_NOT_INITIALIZED,
                              "reset restores deterministic baseline state",
                              "reset did not restore deterministic baseline state"),
        ML_STATUS_ERROR
    );

    status = ML_STATUS_OK;

finish:
    ml_print_test_summary("Reset-contract test", status);
    return status;
}
