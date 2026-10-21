#ifndef ML_STATUS_H
#define ML_STATUS_H

typedef enum {
    ML_STATUS_OK = 0,
    ML_STATUS_ERROR = 1,
    ML_STATUS_INVALID_ARGUMENT = 2,
    ML_STATUS_IO_ERROR = 3,
    ML_STATUS_INVALID_STATE = 4
} ml_status;

/*
 * Stable string conversion for engine status values.
 */
const char* ml_status_to_string(ml_status status);

/*
 * Alias kept to match the roadmap wording more naturally.
 */
const char* ml_strerror(ml_status status);

#endif
