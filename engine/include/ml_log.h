#ifndef ML_LOG_H
#define ML_LOG_H

/*
 * Log severity levels ordered from most verbose to least verbose.
 *
 * Default engine log level will remain INFO, so existing INFO/WARN/ERROR
 * behavior stays familiar while DEBUG is suppressed unless explicitly enabled.
 */
typedef enum {
    ML_LOG_LEVEL_DEBUG = 0,
    ML_LOG_LEVEL_INFO = 1,
    ML_LOG_LEVEL_WARN = 2,
    ML_LOG_LEVEL_ERROR = 3
} ml_log_level;

/*
 * Returns a stable string name for a log level.
 */
const char* ml_log_level_to_string(ml_log_level level);

/*
 * Set the current minimum log level.
 * Messages below this threshold will be suppressed.
 */
void ml_log_set_level(ml_log_level level);

/*
 * Read the current minimum log level.
 */
ml_log_level ml_log_get_level(void);

/*
 * Generic logging function.
 */
void ml_log_message(ml_log_level level, const char* message);

/*
 * Convenience wrappers.
 */
void ml_log_debug(const char* message);
void ml_log_info(const char* message);
void ml_log_warn(const char* message);
void ml_log_error(const char* message);

#endif
