#include "ml_tokenizer_test.h"

int main(void) {
    return ml_run_tokenizer_tests() == ML_STATUS_OK ? 0 : 1;
}
