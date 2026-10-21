#include <stdio.h>

#include "ml_log.h"

static ml_log_level g_ml_log_current_level = ML_LOG_LEVEL_INFO;

static int ml_log_is_valid_level(ml_log_level level) {
    return level == ML_LOG_LEVEL_DEBUG ||
           level == ML_LOG_LEVEL_INFO ||
           level == ML_LOG_LEVEL_WARN ||
           level == ML_LOG_LEVEL_ERROR;
}

const char* ml_log_level_to_string(ml_log_level level) {
    switch (level) {
        case ML_LOG_LEVEL_DEBUG:
            return "DEBUG";
        case ML_LOG_LEVEL_INFO:
            return "INFO";
        case ML_LOG_LEVEL_WARN:
            return "WARN";
        case ML_LOG_LEVEL_ERROR:
            return "ERROR";
        default:
            return "UNKNOWN";
    }
}

void ml_log_set_level(ml_log_level level) {
    if (!ml_log_is_valid_level(level)) {
        return;
    }

    g_ml_log_current_level = level;
}

ml_log_level ml_log_get_level(void) {
    return g_ml_log_current_level;
}

void ml_log_message(ml_log_level level, const char* message) {
    const char* safe_message = message;
    const char* prefix;

    if (!ml_log_is_valid_level(level)) {
        return;
    }

    if (level < g_ml_log_current_level) {
        return;
    }

    if (safe_message == NULL) {
        safe_message = "(null)";
    }

    switch (level) {
        case ML_LOG_LEVEL_DEBUG:
            prefix = "[DEBUG]";
            break;
        case ML_LOG_LEVEL_INFO:
            prefix = "[INFO]";
            break;
        case ML_LOG_LEVEL_WARN:
            prefix = "[WARN]";
            break;
        case ML_LOG_LEVEL_ERROR:
            prefix = "[ERROR]";
            break;
        default:
            prefix = "[UNKNOWN]";
            break;
    }

    printf("%s %s\n", prefix, safe_message);
}

void ml_log_debug(const char* message) {
    ml_log_message(ML_LOG_LEVEL_DEBUG, message);
}

void ml_log_info(const char* message) {
    ml_log_message(ML_LOG_LEVEL_INFO, message);
}

void ml_log_warn(const char* message) {
    ml_log_message(ML_LOG_LEVEL_WARN, message);
}

void ml_log_error(const char* message) {
    ml_log_message(ML_LOG_LEVEL_ERROR, message);
}
