#include <string.h>
#include "ml_validation.h"
#include "ml_string_utils.h"
#include "ml_console.h"

int ml_validate_required_string(const char* check_name, const char* value) {
    if (ml_string_is_null_or_empty(value)) {
        ml_print_check_fail(check_name, "value is missing or empty");
        return 0;
    }

    ml_print_check_ok(check_name, value);
    return 1;
}

int ml_validate_expected_actual_string_match(const char* check_name,
                                             const char* expected,
                                             const char* actual) {
    if (ml_string_is_null_or_empty(expected) || ml_string_is_null_or_empty(actual)) {
        ml_print_check_fail(check_name, "expected or actual value is missing or empty");
        return 0;
    }

    if (strcmp(expected, actual) != 0) {
        ml_print_check_fail_expected_actual(check_name, expected, actual);
        return 0;
    }

    ml_print_check_ok_expected_actual(check_name, expected, actual);
    return 1;
}

int ml_validate_condition(const char* check_name,
                          int condition,
                          const char* true_detail,
                          const char* false_detail) {
    ml_print_check_bool(check_name, condition, true_detail, false_detail);
    return condition ? 1 : 0;
}

int ml_validate_state_match(const char* check_name,
                            const char* expected_state,
                            const char* actual_state) {
    return ml_validate_expected_actual_string_match(check_name,
                                                    expected_state,
                                                    actual_state);
}

int ml_validate_status_match(const char* check_name,
                             ml_status expected_status,
                             ml_status actual_status) {
    return ml_validate_expected_actual_string_match(check_name,
                                                    ml_status_to_string(expected_status),
                                                    ml_status_to_string(actual_status));
}
