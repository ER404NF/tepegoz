#include "ml_sha256_test.h"

int main(void) {
    return ml_run_sha256_tests() == ML_STATUS_OK ? 0 : 1;
}
