#include <stdio.h>
#include "ml_console.h"

void ml_print_escaped_bytes(const uint8_t* bytes, size_t count) {
    size_t i;
    for (i = 0; i < count; ++i) {
        unsigned c = bytes[i];
        if (c == '\\') printf("\\\\");
        else if (c >= 32u && c <= 126u) putchar((int)c);
        else printf("\\x%02X", c);
    }
}

void ml_print_separator(void) {
    printf("----------------------------------------\n");
}

void ml_print_test_header(const char* title) {
    ml_print_separator();
    printf("%s\n", title);
    ml_print_separator();
}

void ml_print_test_summary(const char* test_name, ml_status status) {
    ml_print_separator();

    if (status == ML_STATUS_OK) {
        printf("%s summary: PASS\n", test_name);
    } else {
        printf("%s summary: FAIL (%s)\n",
               test_name,
               ml_status_to_string(status));
    }

    ml_print_separator();
}

void ml_print_kv(const char* key, const char* value) {
    printf("%s: %s\n", key, value);
}

void ml_print_kv_int(const char* key, int value) {
    printf("%s: %d\n", key, value);
}

void ml_print_check_ok(const char* check_name, const char* detail) {
    printf("%s: OK (%s)\n", check_name, detail);
}

void ml_print_check_ok_pair(const char* check_name,
                            const char* left_label,
                            const char* left_value,
                            const char* right_label,
                            const char* right_value) {
    printf("%s: OK (%s='%s', %s='%s')\n",
           check_name,
           left_label, left_value,
           right_label, right_value);
}

void ml_print_check_fail(const char* check_name, const char* detail) {
    printf("%s: FAIL (%s)\n", check_name, detail);
}

void ml_print_check_fail_pair(const char* check_name,
                              const char* left_label,
                              const char* left_value,
                              const char* right_label,
                              const char* right_value) {
    printf("%s: FAIL (%s='%s', %s='%s')\n",
           check_name,
           left_label, left_value,
           right_label, right_value);
}

void ml_print_check_ok_expected_actual(const char* check_name,
                                       const char* expected,
                                       const char* actual) {
    printf("%s: OK (expected='%s', actual='%s')\n",
           check_name,
           expected,
           actual);
}

void ml_print_check_fail_expected_actual(const char* check_name,
                                         const char* expected,
                                         const char* actual) {
    printf("%s: FAIL (expected='%s', actual='%s')\n",
           check_name,
           expected,
           actual);
}

void ml_print_check_bool(const char* check_name,
                         int condition,
                         const char* true_detail,
                         const char* false_detail) {
    if (condition) {
        printf("%s: OK (%s)\n", check_name, true_detail);
    } else {
        printf("%s: FAIL (%s)\n", check_name, false_detail);
    }
}
