#include "ml_status.h"

const char* ml_status_to_string(ml_status status) {
    switch (status) {
        case ML_STATUS_OK:
            return "TEPEGOZ_STATUS_OK";
        case ML_STATUS_ERROR:
            return "TEPEGOZ_STATUS_ERROR";
        case ML_STATUS_INVALID_ARGUMENT:
            return "TEPEGOZ_STATUS_INVALID_ARGUMENT";
        case ML_STATUS_IO_ERROR:
            return "TEPEGOZ_STATUS_IO_ERROR";
        case ML_STATUS_INVALID_STATE:
            return "TEPEGOZ_STATUS_INVALID_STATE";
        default:
            return "TEPEGOZ_STATUS_UNKNOWN";
    }
}

const char* ml_strerror(ml_status status) {
    return ml_status_to_string(status);
}
