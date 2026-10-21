#ifndef ML_ENGINE_H
#define ML_ENGINE_H

#include "ml_status.h"

// Public lifecycle states for diagnostics.
typedef enum {
    ML_ENGINE_STATE_NOT_INITIALIZED = 0,
    ML_ENGINE_STATE_INITIALIZED = 1,
    ML_ENGINE_STATE_SHUTDOWN = 2
} ml_engine_state;

// Returns the engine version string.
const char* ml_engine_version(void);

// Prints the engine startup banner.
void ml_engine_hello(void);

// Initializes the engine and returns a status code.
ml_status ml_engine_init(void);

// Runs a basic internal self-test.
ml_status ml_engine_self_test(void);

// Shuts down the engine cleanly.
void ml_engine_shutdown(void);

// Returns 1 if initialized, 0 otherwise.
int ml_engine_is_initialized(void);

// Returns the current lifecycle state.
ml_engine_state ml_engine_get_state(void);

// Converts engine lifecycle state to readable text.
const char* ml_engine_state_to_string(ml_engine_state state);

// Test-only helper:
// Resets the engine to a deterministic baseline state for tests.
// After this call, the engine must be in NOT_INITIALIZED state.
void ml_engine_reset_for_tests(void);

#endif
