#ifndef ML_VALIDATION_H
#define ML_VALIDATION_H

#include "ml_status.h"

// Validates that a required string is not NULL or empty.
// Returns 1 if valid, 0 if invalid.
// Also prints a standardized check result.
int ml_validate_required_string(const char* check_name, const char* value);

// Validates that two strings match exactly.
// Returns 1 if they match, 0 if they do not.
// Also prints a standardized expected-vs-actual check result.
int ml_validate_expected_actual_string_match(const char* check_name,
                                             const char* expected,
                                             const char* actual);

// Validates a boolean/int condition.
// Returns 1 if condition is true, 0 otherwise.
// Also prints a standardized boolean-style check result.
int ml_validate_condition(const char* check_name,
                          int condition,
                          const char* true_detail,
                          const char* false_detail);

// Validates that an actual state string matches an expected state string.
// Returns 1 if they match, 0 otherwise.
// Also prints a standardized expected-vs-actual check result.
int ml_validate_state_match(const char* check_name,
                            const char* expected_state,
                            const char* actual_state);

// Validates that an actual status matches an expected status.
// Returns 1 if they match, 0 otherwise.
// Also prints a standardized expected-vs-actual check result.
int ml_validate_status_match(const char* check_name,
                             ml_status expected_status,
                             ml_status actual_status);

#endif
