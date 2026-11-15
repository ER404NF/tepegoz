#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ml_dataset_manifest.h"
#include "ml_status.h"
#include "ml_tokenizer.h"

#define CLI_WORKFLOW_COMMAND_MAX 4096u

static int write_source(const char* path, const char* text) {
    FILE* file = fopen(path, "wb");
    const size_t size = strlen(text);
    int ok;
    if (file == NULL) return 0;
    ok = fwrite(text, 1u, size, file) == size;
    if (fclose(file) != 0) ok = 0;
    return ok;
}

static int copy_and_corrupt(const char* source, const char* destination) {
    FILE* input = fopen(source, "rb");
    FILE* output;
    unsigned char buffer[1024];
    size_t count;
    int ok = input != NULL;
    if (!ok) return 0;
    output = fopen(destination, "wb");
    if (output == NULL) {
        (void)fclose(input);
        return 0;
    }
    while ((count = fread(buffer, 1u, sizeof(buffer), input)) != 0u) {
        if (fwrite(buffer, 1u, count, output) != count) ok = 0;
    }
    if (ferror(input)) ok = 0;
    if (ok && fputc(0, output) == EOF) ok = 0;
    if (fclose(input) != 0) ok = 0;
    if (fclose(output) != 0) ok = 0;
    return ok;
}

static int build_manifest(const char* path,
                          const char* train_path,
                          const char* validation_path,
                          const char* test_path) {
    const char* sources[3] = {train_path, validation_path, test_path};
    const ml_dataset_split splits[3] = {
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_VALIDATION,
        ML_DATASET_SPLIT_TEST
    };
    ml_dataset_manifest_record records[3];
    ml_tokenizer tokenizer;
    size_t i;

    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK) return 0;
    for (i = 0u; i < 3u; ++i) {
        ml_dataset_manifest_record_set_empty(&records[i]);
        if (ml_dataset_manifest_record_from_file(
                &records[i], sources[i], "test-fixture-authorized", &tokenizer,
                ML_DATASET_FILTER_VERSION, splits[i]) != ML_STATUS_OK) {
            return 0;
        }
    }
    return ml_dataset_manifest_save_file(path, records, 3u) == ML_STATUS_OK;
}

static int run_command(const char* executable, const char* arguments,
                       int expect_success) {
    char command[CLI_WORKFLOW_COMMAND_MAX];
    const int length = snprintf(command, sizeof(command), "\"%s\" %s",
                                executable, arguments);
    int result;
    if (length < 0 || (size_t)length >= sizeof(command)) return 0;
    result = system(command);
    return expect_success ? result == 0 : result != 0;
}

static void cleanup(void) {
    const char* paths[] = {
        "tr11_cli_train.txt", "tr11_cli_validation.txt", "tr11_cli_test.txt",
        "tr11_cli_alt_train.txt", "tr11_cli_manifest.tezm",
        "tr11_cli_alt_manifest.tezm", "tr11_cli_corrupt.tezm",
        "tr11_cli_mlp.ckpt", "tr11_cli_transformer.ckpt"
    };
    size_t i;
    for (i = 0u; i < sizeof(paths) / sizeof(paths[0]); ++i) {
        (void)remove(paths[i]);
    }
}

int main(int argc, char** argv) {
    const char* mlp_options =
        "--steps 1 --batch 1 --ctx 2 --d_embed 2 --h_dim 4 --lr 0.01 "
        "--eval_every 1 --save_every 1 --seed 123";
    const char* transformer_options =
        "--arch transformer --steps 1 --batch 1 --n_layers 1 --n_heads 1 "
        "--d_model 2 --d_ff 4 --max_seq_len 2 --lr 0.01 --eval_every 1 "
        "--save_every 1 --seed 321";
    char arguments[CLI_WORKFLOW_COMMAND_MAX];
    int ok = argc == 2 && argv[1] != NULL;

    cleanup();
    if (!ok ||
        !write_source("tr11_cli_train.txt",
                      "Alpha training corpus carries cedar maple birch tokens.\n") ||
        !write_source("tr11_cli_validation.txt",
                      "Bravo validation sample holds quartz amber opal text.\n") ||
        !write_source("tr11_cli_test.txt",
                      "Charlie test fixture uses cobalt silver gold words.\n") ||
        !write_source("tr11_cli_alt_train.txt",
                      "Delta alternate training corpus changes identity safely.\n") ||
        !build_manifest("tr11_cli_manifest.tezm", "tr11_cli_train.txt",
                        "tr11_cli_validation.txt", "tr11_cli_test.txt") ||
        !build_manifest("tr11_cli_alt_manifest.tezm", "tr11_cli_alt_train.txt",
                        "tr11_cli_validation.txt", "tr11_cli_test.txt") ||
        !copy_and_corrupt("tr11_cli_manifest.tezm", "tr11_cli_corrupt.tezm")) {
        cleanup();
        return 1;
    }

#define RUN_FORMAT(expect_success, ...)                                      \
    do {                                                                     \
        const int n = snprintf(arguments, sizeof(arguments), __VA_ARGS__);   \
        if (n < 0 || (size_t)n >= sizeof(arguments) ||                       \
            !run_command(argv[1], arguments, expect_success)) {              \
            cleanup();                                                       \
            return 1;                                                        \
        }                                                                    \
    } while (0)

    RUN_FORMAT(1, "train --manifest tr11_cli_manifest.tezm --ckpt "
                  "tr11_cli_mlp.ckpt %s", mlp_options);
    RUN_FORMAT(1, "train --manifest tr11_cli_manifest.tezm --ckpt "
                  "tr11_cli_mlp.ckpt %s", mlp_options);
    RUN_FORMAT(1, "test --manifest tr11_cli_manifest.tezm --ckpt "
                  "tr11_cli_mlp.ckpt %s", mlp_options);
    RUN_FORMAT(1, "infer --ckpt tr11_cli_mlp.ckpt --prompt ab --steps 2 "
                  "--seed 123");

    RUN_FORMAT(1, "train --manifest tr11_cli_manifest.tezm --ckpt "
                  "tr11_cli_transformer.ckpt %s", transformer_options);
    RUN_FORMAT(1, "train --manifest tr11_cli_manifest.tezm --ckpt "
                  "tr11_cli_transformer.ckpt %s", transformer_options);
    RUN_FORMAT(1, "test --manifest tr11_cli_manifest.tezm --ckpt "
                  "tr11_cli_transformer.ckpt %s", transformer_options);
    RUN_FORMAT(1, "infer --arch transformer --ckpt tr11_cli_transformer.ckpt "
                  "--prompt ab --steps 2 --seed 321");

    RUN_FORMAT(0, "train --data tr11_cli_train.txt --manifest "
                  "tr11_cli_manifest.tezm");
    RUN_FORMAT(0, "test --manifest tr11_cli_corrupt.tezm --ckpt "
                  "tr11_cli_mlp.ckpt %s", mlp_options);
    RUN_FORMAT(0, "train --manifest tr11_cli_alt_manifest.tezm --ckpt "
                  "tr11_cli_mlp.ckpt %s", mlp_options);

#undef RUN_FORMAT
    cleanup();
    puts("TR11 CLI manifest workflow: PASS");
    return 0;
}
