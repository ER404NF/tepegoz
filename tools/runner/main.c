#include "ml_console.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

#include "ml_cli.h"
#include "ml_engine.h"
#include "ml_infer.h"
#include "ml_milestone_gate.h"
#include "ml_status.h"
#include "ml_train.h"
#include "ml_transformer_train.h"
#include "ml_transformer_infer.h"

/*
 * Local separator helper.
 * This avoids depending on any console helper name.
 */
static void runner_print_separator(void) {
    printf("----------------------------------------\n");
}

/*
 * Smoke mode preserves the original engine_runner behavior:
 * init -> banner -> self-test -> shutdown.
 */
static int run_smoke_mode(void) {
    ml_status status;

    runner_print_separator();
    printf("Running engine runner smoke...\n");
    runner_print_separator();

    printf("Engine version: %s\n", ml_engine_version());
    printf("Initial engine state: %s\n", ml_engine_state_to_string(ml_engine_get_state()));

    status = ml_engine_init();
    if (status != ML_STATUS_OK) {
        runner_print_separator();
        printf("engine runner smoke summary: FAIL\n");
        runner_print_separator();
        return 1;
    }

    printf("Engine state after init: %s\n", ml_engine_state_to_string(ml_engine_get_state()));

    /*
     * Existing project function.
     * It prints the engine banner and returns void.
     */
    ml_engine_hello();

    status = ml_engine_self_test();
    printf("Self-test status: %s\n", ml_status_to_string(status));

    if (status != ML_STATUS_OK) {
        ml_engine_shutdown();

        runner_print_separator();
        printf("engine runner smoke summary: FAIL\n");
        runner_print_separator();
        return 1;
    }

    /*
     * Existing project function.
     * It returns void, so do not assign it to status.
     */
    ml_engine_shutdown();

    printf("Engine state after shutdown: %s\n", ml_engine_state_to_string(ml_engine_get_state()));

    runner_print_separator();
    printf("engine runner smoke summary: PASS\n");
    runner_print_separator();

    /*
     * Keep the existing internal runner/integration gate.
     * This is not the full roadmap MS3 data-pipeline gate.
     */
    ml_print_ms3_completion_gate(status);

    return 0;
}

static int run_version_mode(void) {
    printf("%s\n", ml_engine_version());
    return 0;
}

static int run_help_mode(const char* executable_name) {
    ml_cli_print_usage(executable_name);
    return 0;
}

/*
 * Loads the dataset, initializes a model from the CLI config, and runs
 * the training loop (with periodic eval-loss reporting and checkpointing,
 * both handled inside ml_train_run itself).
 */
static int run_train_mode(const ml_cli_config* cfg) {
    ml_train_context tc;
    f32 final_loss;
    int exit_code;

    if (cfg->arch == ML_CLI_ARCH_TRANSFORMER) {
        ml_transformer_train_context transformer_context;

        ml_transformer_train_context_set_empty(&transformer_context);
        runner_print_separator();
        printf("TEPEGOZ transformer train mode\n");
        runner_print_separator();
        ml_cli_print_config(cfg);
        if (ml_transformer_train_setup(&transformer_context, cfg) != ML_STATUS_OK ||
            ml_transformer_train_run(&transformer_context, cfg, &final_loss) != ML_STATUS_OK) {
            ml_transformer_train_context_free(&transformer_context);
            printf("transformer train summary: FAIL\n");
            return 1;
        }
        printf("Transformer training complete. Final loss: %.6f\n", (double)final_loss);
        exit_code = transformer_context.checkpoint_save_failures > 0u ? 1 : 0;
        printf("train summary: %s\n", exit_code == 0 ? "PASS" : "FAIL");
        if (cfg->ckpt_path != NULL) {
            printf("checkpoint summary: %s (%zu saved, %zu failed)\n",
                   transformer_context.checkpoint_save_failures > 0u ? "FAIL" :
                   transformer_context.checkpoint_saves > 0u ? "PASS" : "NOT SAVED",
                   transformer_context.checkpoint_saves,
                   transformer_context.checkpoint_save_failures);
        }
        ml_transformer_train_context_free(&transformer_context);
        return exit_code;
    }

    runner_print_separator();
    printf("TEPEGOZ train mode\n");
    runner_print_separator();

    ml_cli_print_config(cfg);
    runner_print_separator();

    if (ml_train_setup(&tc, cfg) != ML_STATUS_OK) {
        printf("Train setup failed: could not load dataset or initialize model.\n");
        runner_print_separator();
        printf("train summary: FAIL\n");
        runner_print_separator();
        return 1;
    }

    printf("Dataset loaded: %zu tokens (%zu train / %zu val)\n",
          tc.dataset.n, tc.dataset.train_n, tc.dataset.val_n);
    printf("Model initialized: ctx=%d d_embed=%d h_dim=%d\n",
          tc.model.ctx, tc.model.d_embed, tc.model.h_dim);
    runner_print_separator();

    if (ml_train_run(&tc, cfg, &final_loss) != ML_STATUS_OK) {
        printf("Training failed.\n");
        ml_train_context_free(&tc);
        runner_print_separator();
        printf("train summary: FAIL\n");
        runner_print_separator();
        return 1;
    }

    runner_print_separator();
    printf("Training complete. Final training-batch loss: %.6f\n", (double)final_loss);
    runner_print_separator();
    printf("train summary: PASS\n");
    runner_print_separator();

    exit_code = tc.checkpoint_save_failures > 0u ? 1 : 0;
    if (cfg->ckpt_path != NULL) {
        printf("checkpoint summary: %s (%zu saved, %zu failed)\n",
               tc.checkpoint_save_failures > 0u ? "FAIL" :
               tc.checkpoint_saves > 0u ? "PASS" : "NOT SAVED",
               tc.checkpoint_saves, tc.checkpoint_save_failures);
    }
    ml_train_context_free(&tc);
    return exit_code;
}

/* Restore the requested checkpoint and report loss from the manifest's TEST
 * partition. Setup authenticates/materializes the manifest and verifies its
 * identity against the checkpoint before this function evaluates any token. */
static int run_test_mode(const ml_cli_config* cfg) {
    f32 test_loss;

    runner_print_separator();
    printf("TEPEGOZ test mode\n");
    runner_print_separator();
    ml_cli_print_config(cfg);
    runner_print_separator();

    if (cfg->arch == ML_CLI_ARCH_TRANSFORMER) {
        ml_transformer_train_context context;
        ml_transformer_train_context_set_empty(&context);
        if (ml_transformer_train_setup(&context, cfg) != ML_STATUS_OK ||
            ml_transformer_test_loss(&context, cfg, &test_loss) != ML_STATUS_OK) {
            ml_transformer_train_context_free(&context);
            printf("test summary: FAIL\n");
            return 1;
        }
        ml_transformer_train_context_free(&context);
    } else {
        ml_train_context context;
        ml_train_context_set_empty(&context);
        if (ml_train_setup(&context, cfg) != ML_STATUS_OK ||
            ml_train_test_loss(&context, cfg, &test_loss) != ML_STATUS_OK) {
            ml_train_context_free(&context);
            printf("test summary: FAIL\n");
            return 1;
        }
        ml_train_context_free(&context);
    }

    printf("Test loss: %.6f\n", (double)test_loss);
    printf("test summary: PASS\n");
    return 0;
}

/*
 * Loads a model checkpoint and autoregressively generates text continuing
 * cfg->prompt, printing the prompt followed by the generated bytes.
 */
static int run_infer_mode(const ml_cli_config* cfg) {
    uint8_t* generated;
    size_t generated_count;

    if (cfg->arch == ML_CLI_ARCH_TRANSFORMER) {
        if (cfg->steps <= 0) return 1;
        generated = (uint8_t*)malloc((size_t)cfg->steps);
        if (generated == NULL) return 1;
        if (ml_transformer_generate(cfg, generated, (size_t)cfg->steps,
                                    &generated_count) != ML_STATUS_OK) {
            free(generated);
            printf("transformer infer summary: FAIL\n");
            return 1;
        }
        printf("Generated text:\n");
        if (cfg->prompt != NULL) {
            ml_print_escaped_bytes((const uint8_t*)cfg->prompt, strlen(cfg->prompt));
        }
        ml_print_escaped_bytes(generated, generated_count);
        putchar('\n');
        printf("infer summary: PASS\n");
        free(generated);
        return 0;
    }

    runner_print_separator();
    printf("TEPEGOZ infer mode\n");
    runner_print_separator();

    ml_cli_print_config(cfg);
    runner_print_separator();

    if (cfg->steps <= 0) {
        printf("Invalid steps: must generate at least one byte.\n");
        runner_print_separator();
        printf("infer summary: FAIL\n");
        runner_print_separator();
        return 1;
    }

    generated = (uint8_t*)malloc((size_t)cfg->steps);
    if (generated == NULL) {
        printf("Out of memory allocating the generation buffer.\n");
        runner_print_separator();
        printf("infer summary: FAIL\n");
        runner_print_separator();
        return 1;
    }

    if (ml_generate(cfg, generated, (size_t)cfg->steps, &generated_count) != ML_STATUS_OK) {
        printf("Generation failed: could not load checkpoint or run the model.\n");
        free(generated);
        runner_print_separator();
        printf("infer summary: FAIL\n");
        runner_print_separator();
        return 1;
    }

    printf("Generated text:\n");
    runner_print_separator();

    if (cfg->prompt != NULL) {
        ml_print_escaped_bytes((const uint8_t*)cfg->prompt, strlen(cfg->prompt));
    }

    ml_print_escaped_bytes(generated, generated_count);
    putchar('\n');

    runner_print_separator();
    printf("infer summary: PASS\n");
    runner_print_separator();

    free(generated);
    return 0;
}

int main(int argc, char** argv) {
    ml_cli_config cfg;
    ml_status status;

    status = ml_cli_parse(argc, argv, &cfg);
    if (status != ML_STATUS_OK) {
        printf("Invalid command-line arguments.\n\n");
        ml_cli_print_usage(argc > 0 ? argv[0] : "engine_runner");
        return 1;
    }

    switch (cfg.mode) {
        case ML_CLI_MODE_SMOKE:
            return run_smoke_mode();

        case ML_CLI_MODE_VERSION:
            return run_version_mode();

        case ML_CLI_MODE_HELP:
            return run_help_mode(argc > 0 ? argv[0] : "engine_runner");

        case ML_CLI_MODE_TRAIN:
            return run_train_mode(&cfg);

        case ML_CLI_MODE_TEST:
            return run_test_mode(&cfg);

        case ML_CLI_MODE_INFER:
            return run_infer_mode(&cfg);

        default:
            printf("Unknown runner mode.\n");
            return 1;
    }
}
