#include <stdio.h>

#include "ml_milestone_gate.h"
#include "ml_console.h"
#include "ml_transformer.h"

static void ml_print_gate_line(const char* label, int passed) {
    printf("%s: %s\n", label, passed ? "PASS" : "FAIL");
}

void ml_print_ms1_completion_gate(
    ml_status engine_smoke_status,
    ml_status identity_status,
    ml_status negative_lifecycle_status,
    ml_status reinitialization_status,
    ml_status double_shutdown_status,
    ml_status double_initialization_status,
    ml_status shutdown_without_init_status,
    ml_status banner_safety_status,
    ml_status reset_contract_status) {

    const int negative_lifecycle_ok =
        negative_lifecycle_status == ML_STATUS_OK &&
        reinitialization_status == ML_STATUS_OK &&
        double_shutdown_status == ML_STATUS_OK &&
        double_initialization_status == ML_STATUS_OK &&
        shutdown_without_init_status == ML_STATUS_OK;

    const int all_ok =
        engine_smoke_status == ML_STATUS_OK &&
        identity_status == ML_STATUS_OK &&
        negative_lifecycle_ok &&
        banner_safety_status == ML_STATUS_OK &&
        reset_contract_status == ML_STATUS_OK;

    ml_print_separator();
    printf("MS1 COMPLETION GATE\n");
    ml_print_separator();

    /* Execution demonstrates a usable toolchain, not a separate test result. */
    printf("Toolchain bootstrap: executable built and running (no dedicated test)\n");
    ml_print_gate_line("Engine lifecycle skeleton", engine_smoke_status == ML_STATUS_OK);
    ml_print_gate_line("Engine identity/config", identity_status == ML_STATUS_OK);
    ml_print_gate_line("Build metadata", all_ok);
    ml_print_gate_line("Console helper layer", banner_safety_status == ML_STATUS_OK);
    ml_print_gate_line("Validation helper layer", all_ok);
    ml_print_gate_line("Startup test suite", all_ok);
    ml_print_gate_line("Negative lifecycle coverage", negative_lifecycle_ok);
    ml_print_gate_line("Reset contract", reset_contract_status == ML_STATUS_OK);

    ml_print_separator();
    printf("MS1 FINAL RESULT: %s\n", all_ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_ms2_completion_gate(
    ml_status cli_status,
    ml_status timer_status,
    ml_status rng_status) {

    const int cli_ok = cli_status == ML_STATUS_OK;
    const int all_ok = cli_ok && timer_status == ML_STATUS_OK && rng_status == ML_STATUS_OK;

    ml_print_separator();
    printf("MS2 COMPLETION GATE\n");
    ml_print_separator();

    /* CLI line items share one underlying test (ml_run_cli_tests), so they
     * share its real status rather than each claiming independent coverage. */
    ml_print_gate_line("CLI config struct", cli_ok);
    ml_print_gate_line("CLI parser", cli_ok);
    ml_print_gate_line("CLI help mode", cli_ok);
    ml_print_gate_line("CLI train mode parsing", cli_ok);
    ml_print_gate_line("CLI infer mode parsing", cli_ok);
    ml_print_gate_line("CLI invalid-argument rejection", cli_ok);
    ml_print_gate_line("Runner CLI wiring", all_ok);

    ml_print_gate_line("Status/error handling", all_ok);
    ml_print_gate_line("Logging layer", all_ok);
    ml_print_gate_line("Timer utility", timer_status == ML_STATUS_OK);
    ml_print_gate_line("Deterministic RNG", rng_status == ML_STATUS_OK);
    ml_print_gate_line("Startup test integration", all_ok);
    ml_print_gate_line("Core engine utilities milestone", all_ok);

    ml_print_separator();
    printf("MS2 FINAL RESULT: %s\n", all_ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_ms3_completion_gate(ml_status self_test_status) {
    const int ok = self_test_status == ML_STATUS_OK;

    ml_print_separator();
    printf("MS3 COMPLETION GATE\n");
    ml_print_separator();

    /* This gate reports on one runner-level integration check
     * (init -> hello -> self-test -> shutdown), so all line items share
     * that single real result. */
    ml_print_gate_line("Separate runner entry point", ok);
    ml_print_gate_line("Reusable engine target", ok);
    ml_print_gate_line("Hello-engine runner path", ok);
    ml_print_gate_line("External public-header call path", ok);
    ml_print_gate_line("Runner smoke flow", ok);

    ml_print_separator();
    printf("MS3 FINAL RESULT: %s\n", ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_ms3_data_completion_gate(ml_status dataset_status) {
    const int ok = dataset_status == ML_STATUS_OK;

    ml_print_separator();
    printf("MS3-DATA COMPLETION GATE\n");
    ml_print_separator();

    /* All line items come from one underlying test, top_run_dataset_tests. */
    ml_print_gate_line("Raw byte file loading", ok);
    ml_print_gate_line("Byte token storage", ok);
    ml_print_gate_line("Dataset free/reset ownership", ok);
    ml_print_gate_line("Train/validation split", ok);
    ml_print_gate_line("Byte batch allocation", ok);
    ml_print_gate_line("Context-to-next-byte sampling", ok);
    ml_print_gate_line("Deterministic sampling", ok);
    ml_print_gate_line("Validation-range sampling", ok);
    ml_print_gate_line("Invalid-input protection", ok);
    ml_print_gate_line("Startup test integration", ok);

    ml_print_separator();
    printf("MS3-DATA FINAL RESULT: %s\n", ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_ms4_completion_gate(ml_status tensor_status) {
    const int ok = tensor_status == ML_STATUS_OK;

    ml_print_separator();
    printf("MS4 COMPLETION GATE\n");
    ml_print_separator();

    /* All line items come from one underlying test, top_run_tensor_tests. */
    ml_print_gate_line("Matrix alloc/free contract", ok);
    ml_print_gate_line("Zero/fill/copy", ok);
    ml_print_gate_line("Matmul (known-answer)", ok);
    ml_print_gate_line("Bias add (rowwise)", ok);
    ml_print_gate_line("ReLU", ok);
    ml_print_gate_line("Transpose", ok);
    ml_print_gate_line("Softmax (rowwise, stable)", ok);
    ml_print_gate_line("Cross-entropy loss", ok);
    ml_print_gate_line("Softmax/cross-entropy gradient", ok);
    ml_print_gate_line("ReLU backward", ok);
    ml_print_gate_line("Bias gradient (rowwise)", ok);
    ml_print_gate_line("Parameter update (axpy)", ok);
    ml_print_gate_line("Weight initialization (uniform random)", ok);
    ml_print_gate_line("Embedding lookup (gather)", ok);
    ml_print_gate_line("Embedding backward (scatter-add)", ok);
    ml_print_gate_line("Scale (temperature)", ok);
    ml_print_gate_line("Top-k masking (composes with softmax)", ok);
    ml_print_gate_line("Multinomial sampling (statistically verified)", ok);
    ml_print_gate_line("Finite/stats utilities", ok);
    ml_print_gate_line("Invalid-input rejection coverage", ok);

    ml_print_separator();
    printf("MS4 FINAL RESULT: %s\n", ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_ms5_completion_gate(ml_status model_status) {
    const int ok = model_status == ML_STATUS_OK;

    ml_print_separator();
    printf("MS5 COMPLETION GATE\n");
    ml_print_separator();

    /* All line items come from one underlying test, ml_run_model_tests. */
    ml_print_gate_line("Model struct definition", ok);
    ml_print_gate_line("Model init (alloc + randomized weights, zeroed biases)", ok);
    ml_print_gate_line("Model free (idempotent)", ok);
    ml_print_gate_line("Model validity contract", ok);
    ml_print_gate_line("Deterministic init given fixed seed", ok);
    ml_print_gate_line("Activations alloc/free contract", ok);
    ml_print_gate_line("Forward pass (known-answer)", ok);
    ml_print_gate_line("Gradients alloc/free contract", ok);
    ml_print_gate_line("Backward pass (numerical gradient check)", ok);
    ml_print_gate_line("SGD parameter update (known-answer)", ok);
    ml_print_gate_line("End-to-end: one SGD step reduces loss", ok);
    ml_print_gate_line("Checkpoint I/O (temporary save, transactional load, corruption rejection)", ok);

    ml_print_separator();
    printf("MS5 FINAL RESULT: %s\n", ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_ms6_completion_gate(ml_status train_status) {
    const int ok = train_status == ML_STATUS_OK;

    ml_print_separator();
    printf("MS6 COMPLETION GATE\n");
    ml_print_separator();

    /* All line items come from one underlying test, ml_run_train_tests. */
    ml_print_gate_line("Training context setup (load dataset, split, seed, init model)", ok);
    ml_print_gate_line("Deterministic setup given fixed seed", ok);
    ml_print_gate_line("Core training step loop (sample, forward, backward, SGD update)", ok);
    ml_print_gate_line("Invalid-input rejection coverage (setup and run)", ok);
    ml_print_gate_line("Validation-loss reporting reflects the true validation split", ok);
    ml_print_gate_line("Periodic checkpoint save wiring (correct cadence)", ok);

    ml_print_separator();
    printf("MS6 FINAL RESULT: %s\n", ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_ms7_completion_gate(ml_status infer_status) {
    const int ok = infer_status == ML_STATUS_OK;

    ml_print_separator();
    printf("MS7 COMPLETION GATE\n");
    ml_print_separator();

    /* All line items come from one underlying test, ml_run_infer_tests. */
    ml_print_gate_line("Checkpoint load into a fresh model", ok);
    ml_print_gate_line("Context seeded from prompt (short-prompt rejection policy)", ok);
    ml_print_gate_line("Autoregressive generation loop (context window slides correctly)", ok);
    ml_print_gate_line("Generation reflects a trained pattern (behavioral check)", ok);
    ml_print_gate_line("Deterministic generation given fixed seed", ok);
    ml_print_gate_line("Invalid-input rejection coverage", ok);

    ml_print_separator();
    printf("MS7 FINAL RESULT: %s\n", ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_tr1_completion_gate(ml_status transformer_foundation_status,
                                  ml_status baseline_status) {
    const int foundation_ok = transformer_foundation_status == ML_STATUS_OK;
    const int baseline_ok = baseline_status == ML_STATUS_OK;
    const int ok = foundation_ok && baseline_ok;

    ml_print_separator();
    printf("TR1 COMPLETION GATE\n");
    ml_print_separator();

    /* Each line derives from the dedicated suite or its explicit dependency. */
    ml_print_gate_line("MS1-MS7 regression baseline", baseline_ok);
    ml_print_gate_line("Generic softmax backward", foundation_ok);
    ml_print_gate_line("LayerNorm forward (known-answer and constant-row)", foundation_ok);
    ml_print_gate_line("LayerNorm backward (numerical gradient check)", foundation_ok);
    ml_print_gate_line("Causal self-attention forward", foundation_ok);
    ml_print_gate_line("Strict future-token masking", foundation_ok);
    ml_print_gate_line("Causal self-attention backward (numerical gradient check)", foundation_ok);
    ml_print_gate_line("Transformer primitive invalid-input rejection", foundation_ok);

    ml_print_separator();
    printf("TR1 FINAL RESULT: %s\n", ok ? "PASS" : "FAIL");
    ml_print_separator();
}

/*
 * Configurations whose footprint the TR3 gate reports. This is a reporting
 * table only: the suite in ml_transformer_test.c owns the expected values.
 * Field order: d_model, d_ff, n_layers, max_seq_len, n_heads.
 */
static const ml_transformer_config k_tr3_report_configs[] = {
    { 1, 4, 1, 1, 1 },
    { 2, 8, 1, 4, 1 },
    { 4, 16, 2, 8, 1 },
    { 8, 32, 3, 16, 1 },
    { 16, 64, 2, 32, 1 },
    { 32, 128, 4, 64, 1 },
};

/* Prints one footprint line from live API calls; returns 1 if both succeeded. */
static int ml_print_tr3_footprint_line(const ml_transformer_config* config) {
    size_t count = 0u;
    size_t bytes = 0u;
    const int ok = ml_transformer_config_param_count(config, &count) == ML_STATUS_OK &&
                   ml_transformer_config_param_bytes(config, &bytes) == ML_STATUS_OK;

    if (ok) {
        printf("  d_model=%d d_ff=%d n_layers=%d max_seq_len=%d: %lu parameters, %lu bytes\n",
               config->d_model, config->d_ff, config->n_layers, config->max_seq_len,
               (unsigned long)count, (unsigned long)bytes);
    } else {
        printf("  d_model=%d d_ff=%d n_layers=%d max_seq_len=%d: size query FAILED\n",
               config->d_model, config->d_ff, config->n_layers, config->max_seq_len);
    }

    return ok;
}

void ml_print_tr3_completion_gate(ml_status lifecycle_status,
                                  ml_status workspace_status,
                                  ml_status block_status,
                                  ml_status forward_status,
                                  ml_status backward_status,
                                  ml_status training_status,
                                  ml_status checkpoint_status,
                                  ml_status inference_status,
                                  ml_status baseline_status) {
    const int lifecycle_ok = lifecycle_status == ML_STATUS_OK;
    const int workspace_ok = workspace_status == ML_STATUS_OK;
    const int block_ok = block_status == ML_STATUS_OK;
    const int forward_ok = forward_status == ML_STATUS_OK;
    const int backward_ok = backward_status == ML_STATUS_OK;
    const int training_ok = training_status == ML_STATUS_OK;
    const int checkpoint_ok = checkpoint_status == ML_STATUS_OK;
    const int inference_ok = inference_status == ML_STATUS_OK;
    const int baseline_ok = baseline_status == ML_STATUS_OK;
    int footprint_ok = 1;
    int all_ok;
    size_t i;

    ml_print_separator();
    printf("TR3 COMPLETION GATE\n");
    ml_print_separator();

    printf("Parameter count and byte footprint (live API queries):\n");
    for (i = 0; i < sizeof(k_tr3_report_configs) / sizeof(k_tr3_report_configs[0]); ++i) {
        if (!ml_print_tr3_footprint_line(&k_tr3_report_configs[i])) {
            footprint_ok = 0;
        }
    }

    all_ok = baseline_ok && footprint_ok && lifecycle_ok && workspace_ok &&
             block_ok && forward_ok && backward_ok && training_ok &&
             checkpoint_ok && inference_ok;

    ml_print_gate_line("MS1-MS7 and TR1 regression baseline", baseline_ok);
    ml_print_gate_line("TR3-A parameter lifecycle", lifecycle_ok && footprint_ok);
    ml_print_gate_line("TR3-B activation/workspace lifecycle", workspace_ok);
    ml_print_gate_line("TR3-C complete block forward", block_ok);
    ml_print_gate_line("TR3-D complete model forward", forward_ok);
    ml_print_gate_line("TR3-E complete backward pass", backward_ok);
    ml_print_gate_line("TR3-F optimizer and training integration", training_ok);
    ml_print_gate_line("TR3-G checkpoint and deterministic resume", checkpoint_ok);
    ml_print_gate_line("TR3-H autoregressive inference", inference_ok);
    ml_print_gate_line("TR3-I end-to-end acceptance", all_ok);

    ml_print_separator();
    printf("TR3-A COMPONENT RESULT: %s\n",
           lifecycle_ok && baseline_ok && footprint_ok ? "PASS" : "FAIL");
    printf("TR3 FINAL RESULT: %s\n", all_ok ? "PASS" : "FAIL");
    ml_print_separator();
}

void ml_print_tr10_completion_gate(ml_status lifecycle_status,
                                   ml_status workspace_status,
                                   ml_status block_status,
                                   ml_status forward_status,
                                   ml_status backward_status,
                                   ml_status training_status,
                                   ml_status checkpoint_status,
                                   ml_status inference_status,
                                   ml_status baseline_status) {
    const int lifecycle_ok = lifecycle_status == ML_STATUS_OK;
    const int workspace_ok = workspace_status == ML_STATUS_OK;
    const int block_ok = block_status == ML_STATUS_OK;
    const int forward_ok = forward_status == ML_STATUS_OK;
    const int backward_ok = backward_status == ML_STATUS_OK;
    const int training_ok = training_status == ML_STATUS_OK;
    const int checkpoint_ok = checkpoint_status == ML_STATUS_OK;
    const int inference_ok = inference_status == ML_STATUS_OK;
    const int baseline_ok = baseline_status == ML_STATUS_OK;
    const int all_ok = baseline_ok && lifecycle_ok && workspace_ok &&
                       block_ok && forward_ok && backward_ok && training_ok &&
                       checkpoint_ok && inference_ok;

    ml_print_separator();
    printf("TR10 COMPLETION GATE\n");
    ml_print_separator();

    ml_print_gate_line("Preserved MS1-MS7 and TR1 regression baseline", baseline_ok);
    ml_print_gate_line("Multi-head config, partition, and concatenation", lifecycle_ok);
    ml_print_gate_line("Multi-layer/multi-head workspace ownership", workspace_ok);
    ml_print_gate_line("Multi-layer residual and normalization behavior", block_ok);
    ml_print_gate_line("Per-head causal forward and deterministic output", forward_ok);
    ml_print_gate_line("Per-head backward and numerical gradients", backward_ok);
    ml_print_gate_line("Optimizer coverage and deep tiny-model training", training_ok);
    ml_print_gate_line("Versioned checkpoint migration and exact resume", checkpoint_ok);
    ml_print_gate_line("KV-cache equivalence, reset, and context rollover", inference_ok);

    ml_print_separator();
    printf("TR10 FINAL RESULT: %s\n", all_ok ? "PASS" : "FAIL");
    ml_print_separator();
}
