#include <stdio.h>
#include <string.h>

#include "ml_transformer_runtime_test.h"

int main(int argc, char** argv) {
    ml_status status;
    if (argc != 2) {
        fprintf(stderr,
                "usage: transformer_runtime_runner "
                "training|checkpoint-roundtrip|checkpoint-corruption|"
                "checkpoint-resume|inference\n");
        return 2;
    }
    if (strcmp(argv[1], "training") == 0) {
        status = ml_run_transformer_training_tests();
    } else if (strcmp(argv[1], "checkpoint-roundtrip") == 0) {
        status = ml_run_transformer_checkpoint_roundtrip_tests();
    } else if (strcmp(argv[1], "checkpoint-corruption") == 0) {
        status = ml_run_transformer_checkpoint_corruption_tests();
    } else if (strcmp(argv[1], "checkpoint-resume") == 0) {
        status = ml_run_transformer_checkpoint_resume_tests();
    } else if (strcmp(argv[1], "inference") == 0) {
        status = ml_run_transformer_inference_tests();
    } else {
        fprintf(stderr, "unknown transformer test group: %s\n", argv[1]);
        return 2;
    }
    return status == ML_STATUS_OK ? 0 : 1;
}
