#ifndef ML_SMOKE_TEST_H
#define ML_SMOKE_TEST_H

#include "ml_status.h"

// Runs the standard engine happy-path smoke test.
ml_status ml_run_engine_smoke_test(void);

// Runs negative lifecycle checks for the engine.
ml_status ml_run_engine_negative_lifecycle_test(void);

// Runs a dedicated reinitialization lifecycle test.
ml_status ml_run_engine_reinitialization_test(void);

// Runs a dedicated double-shutdown behavior test.
ml_status ml_run_engine_double_shutdown_test(void);

// Runs a dedicated double-initialization behavior test.
ml_status ml_run_engine_double_initialization_test(void);

// Runs a dedicated shutdown-without-initialization behavior test.
ml_status ml_run_engine_shutdown_without_init_test(void);

// Runs a dedicated banner-safety test.
ml_status ml_run_engine_banner_safety_test(void);

// Runs a dedicated engine identity consistency test.
ml_status ml_run_engine_identity_test(void);

// Runs a dedicated test-reset contract test.
ml_status ml_run_engine_reset_contract_test(void);

#endif
