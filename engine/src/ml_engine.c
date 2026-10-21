#include "ml_engine.h"
#include "ml_log.h"
#include "ml_banner.h"
#include "ml_config.h"

static ml_engine_state g_engine_state = ML_ENGINE_STATE_NOT_INITIALIZED;

const char* ml_engine_version(void) {
    return ml_config_engine_version();
}

int ml_engine_is_initialized(void) {
    return g_engine_state == ML_ENGINE_STATE_INITIALIZED;
}

ml_engine_state ml_engine_get_state(void) {
    return g_engine_state;
}

const char* ml_engine_state_to_string(ml_engine_state state) {
    switch (state) {
        case ML_ENGINE_STATE_NOT_INITIALIZED:
            return "TEPEGOZ_STATE_NOT_INITIALIZED";
        case ML_ENGINE_STATE_INITIALIZED:
            return "TEPEGOZ_STATE_INITIALIZED";
        case ML_ENGINE_STATE_SHUTDOWN:
            return "TEPEGOZ_STATE_SHUTDOWN";
        default:
            return "TEPEGOZ_STATE_UNKNOWN";
    }
}

void ml_engine_hello(void) {
    if (g_engine_state == ML_ENGINE_STATE_NOT_INITIALIZED) {
        ml_log_error("Cannot print engine banner: TEPEGOZ not initialized");
        return;
    }

    if (g_engine_state == ML_ENGINE_STATE_SHUTDOWN) {
        ml_log_error("Cannot print engine banner: TEPEGOZ already shut down");
        return;
    }

    ml_banner_print_startup();
}

ml_status ml_engine_init(void) {
    if (g_engine_state == ML_ENGINE_STATE_INITIALIZED) {
        ml_log_warn("TEPEGOZ is already initialized");
        return ML_STATUS_OK;
    }

    if (g_engine_state == ML_ENGINE_STATE_SHUTDOWN) {
        ml_log_warn("Reinitializing TEPEGOZ after shutdown");
    } else {
        ml_log_info("Initializing TEPEGOZ");
    }

    g_engine_state = ML_ENGINE_STATE_INITIALIZED;
    return ML_STATUS_OK;
}

ml_status ml_engine_self_test(void) {
    const char* engine_name;
    const char* engine_version;

    if (g_engine_state == ML_ENGINE_STATE_NOT_INITIALIZED) {
        ml_log_error("Cannot run self-test: TEPEGOZ not initialized");
        return ML_STATUS_INVALID_STATE;
    }

    if (g_engine_state == ML_ENGINE_STATE_SHUTDOWN) {
        ml_log_error("Cannot run self-test: TEPEGOZ already shut down");
        return ML_STATUS_INVALID_STATE;
    }

    engine_name = ml_config_engine_name();
    engine_version = ml_config_engine_version();

    if (engine_name == 0 || engine_name[0] == '\0') {
        return ML_STATUS_ERROR;
    }

    if (engine_version == 0 || engine_version[0] == '\0') {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

void ml_engine_shutdown(void) {
    if (g_engine_state == ML_ENGINE_STATE_SHUTDOWN) {
        ml_log_warn("TEPEGOZ is already shut down");
        return;
    }

    if (g_engine_state == ML_ENGINE_STATE_NOT_INITIALIZED) {
        ml_log_warn("TEPEGOZ was never initialized");
        g_engine_state = ML_ENGINE_STATE_SHUTDOWN;
        return;
    }

    ml_log_info("Shutting down TEPEGOZ");
    g_engine_state = ML_ENGINE_STATE_SHUTDOWN;
}

void ml_engine_reset_for_tests(void) {
    g_engine_state = ML_ENGINE_STATE_NOT_INITIALIZED;
}
