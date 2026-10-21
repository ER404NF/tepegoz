#include <stdio.h>

#include "ml_startup_tests.h"
#include "ml_status.h"

int main(void) {
    ml_status status = ml_run_startup_test_suite();

    if (status != ML_STATUS_OK) {
        printf("Startup test suite failed: %s\n", ml_status_to_string(status));
        return 1;
    }

    /*
     * MS1, MS2, and MS3-DATA gates are printed inside
     * ml_run_startup_test_suite(), derived from real per-test statuses.
     */

    return 0;
}
