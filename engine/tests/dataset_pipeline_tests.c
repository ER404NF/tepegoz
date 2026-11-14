#include "ml_dataset_pipeline_test.h"

int main(void) {
    return ml_run_dataset_pipeline_tests() == ML_STATUS_OK ? 0 : 1;
}
