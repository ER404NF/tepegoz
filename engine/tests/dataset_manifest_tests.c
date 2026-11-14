#include "ml_dataset_manifest_test.h"

int main(void) {
    return ml_run_dataset_manifest_tests() == ML_STATUS_OK ? 0 : 1;
}
