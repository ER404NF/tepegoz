#ifndef ML_CONSOLE_H
#define ML_CONSOLE_H

#include "ml_status.h"
#include <stddef.h>
#include <stdint.h>

/* Terminal-safe ASCII rendering: nonprintable/non-ASCII bytes use \\xHH,
 * and a literal backslash uses \\\\. The raw bytes remain available via API. */
void ml_print_escaped_bytes(const uint8_t* bytes, size_t count);

// Prints a standard console separator line.
void ml_print_separator(void);

// Prints a standard test header with separators.
void ml_print_test_header(const char* title);

// Prints a standard test summary block.
void ml_print_test_summary(const char* test_name, ml_status status);

// Prints a simple key/value line.
void ml_print_kv(const char* key, const char* value);

// Prints a simple key/integer-value line.
void ml_print_kv_int(const char* key, int value);

// Prints a successful check result.
void ml_print_check_ok(const char* check_name, const char* detail);

// Prints a successful check result with two compared values.
void ml_print_check_ok_pair(const char* check_name,
                            const char* left_label,
                            const char* left_value,
                            const char* right_label,
                            const char* right_value);

// Prints a failed check result.
void ml_print_check_fail(const char* check_name, const char* detail);

// Prints a failed check result with two compared values.
void ml_print_check_fail_pair(const char* check_name,
                              const char* left_label,
                              const char* left_value,
                              const char* right_label,
                              const char* right_value);

// Prints a successful expected-vs-actual check.
void ml_print_check_ok_expected_actual(const char* check_name,
                                       const char* expected,
                                       const char* actual);

// Prints a failed expected-vs-actual check.
void ml_print_check_fail_expected_actual(const char* check_name,
                                         const char* expected,
                                         const char* actual);

// Prints a boolean-style check result.
void ml_print_check_bool(const char* check_name,
                         int condition,
                         const char* true_detail,
                         const char* false_detail);

#endif
