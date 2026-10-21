#include "ml_string_utils.h"

int ml_string_is_null_or_empty(const char* value) {
    return (value == 0 || value[0] == '\0');
}
