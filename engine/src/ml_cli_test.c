#include "ml_cli_test.h"

#include <stdio.h>
#include <string.h>

#include "ml_cli.h"
#include "ml_console.h"

static ml_status ml_cli_test_defaults(void) {
    char* argv[] = {"engine_runner"};
    ml_cli_config cfg;

    if (ml_cli_parse(1, argv, &cfg) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (cfg.mode != ML_CLI_MODE_SMOKE) {
        return ML_STATUS_ERROR;
    }

    if (cfg.seed != 1337ULL || cfg.steps != 1000 || cfg.batch != 16 || cfg.ctx != 8) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_help(void) {
    char* argv[] = {"engine_runner", "--help"};
    ml_cli_config cfg;

    if (ml_cli_parse(2, argv, &cfg) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (cfg.mode != ML_CLI_MODE_HELP) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_train_parse(void) {
    char* argv[] = {
        "engine_runner", "train",
        "--data", "data/tiny.txt",
        "--seed", "42",
        "--steps", "25",
        "--batch", "4",
        "--ctx", "3",
        "--d_embed", "8",
        "--h_dim", "16",
        "--lr", "0.005",
        "--eval_every", "5",
        "--save_every", "10",
        "--ckpt", "checkpoints/tiny.bin"
    };

    ml_cli_config cfg;
    int argc = (int)(sizeof(argv) / sizeof(argv[0]));

    if (ml_cli_parse(argc, argv, &cfg) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (cfg.mode != ML_CLI_MODE_TRAIN) {
        return ML_STATUS_ERROR;
    }

    if (cfg.data_path == NULL || strcmp(cfg.data_path, "data/tiny.txt") != 0) {
        return ML_STATUS_ERROR;
    }

    if (cfg.ckpt_path == NULL || strcmp(cfg.ckpt_path, "checkpoints/tiny.bin") != 0) {
        return ML_STATUS_ERROR;
    }

    if (cfg.seed != 42ULL || cfg.steps != 25 || cfg.batch != 4 || cfg.ctx != 3) {
        return ML_STATUS_ERROR;
    }

    if (cfg.d_embed != 8 || cfg.h_dim != 16 || cfg.eval_every != 5 || cfg.save_every != 10) {
        return ML_STATUS_ERROR;
    }

    if (cfg.lr < 0.004999 || cfg.lr > 0.005001) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_infer_parse(void) {
    char* argv[] = {
        "engine_runner", "infer",
        "--ckpt", "checkpoints/tiny.bin",
        "--prompt", "hel",
        "--steps", "12",
        "--temp", "0.8",
        "--topk", "5",
        "--seed", "99"
    };

    ml_cli_config cfg;
    int argc = (int)(sizeof(argv) / sizeof(argv[0]));

    if (ml_cli_parse(argc, argv, &cfg) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (cfg.mode != ML_CLI_MODE_INFER) {
        return ML_STATUS_ERROR;
    }

    if (cfg.ckpt_path == NULL || strcmp(cfg.ckpt_path, "checkpoints/tiny.bin") != 0) {
        return ML_STATUS_ERROR;
    }

    if (cfg.prompt == NULL || strcmp(cfg.prompt, "hel") != 0) {
        return ML_STATUS_ERROR;
    }

    if (cfg.steps != 12 || cfg.topk != 5 || cfg.seed != 99ULL) {
        return ML_STATUS_ERROR;
    }

    if (cfg.temp < 0.799999 || cfg.temp > 0.800001) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_train_optimizer_defaults(void) {
    char* argv[] = {"engine_runner", "train", "--data", "data/tiny.txt"};
    ml_cli_config cfg;
    int argc = (int)(sizeof(argv) / sizeof(argv[0]));

    if (ml_cli_parse(argc, argv, &cfg) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (cfg.optimizer != ML_CLI_OPTIMIZER_SGD) {
        return ML_STATUS_ERROR;
    }

    if (cfg.beta1 < 0.899999 || cfg.beta1 > 0.900001) {
        return ML_STATUS_ERROR;
    }

    if (cfg.beta2 < 0.998999 || cfg.beta2 > 0.999001) {
        return ML_STATUS_ERROR;
    }

    if (cfg.eps < 0.99999e-8 || cfg.eps > 1.00001e-8) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_train_adam_flags(void) {
    char* argv[] = {
        "engine_runner", "train",
        "--data", "data/tiny.txt",
        "--optimizer", "adam",
        "--beta1", "0.8",
        "--beta2", "0.99",
        "--eps", "0.000001"
    };
    ml_cli_config cfg;
    int argc = (int)(sizeof(argv) / sizeof(argv[0]));

    if (ml_cli_parse(argc, argv, &cfg) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (cfg.optimizer != ML_CLI_OPTIMIZER_ADAM) {
        return ML_STATUS_ERROR;
    }

    if (strcmp(ml_cli_optimizer_to_string(cfg.optimizer), "adam") != 0) {
        return ML_STATUS_ERROR;
    }

    if (cfg.beta1 < 0.799999 || cfg.beta1 > 0.800001) {
        return ML_STATUS_ERROR;
    }

    if (cfg.beta2 < 0.989999 || cfg.beta2 > 0.990001) {
        return ML_STATUS_ERROR;
    }

    if (cfg.eps < 0.999999e-6 || cfg.eps > 1.000001e-6) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_train_optimizer_rejects_invalid(void) {
    char* unknown_optimizer[] = {
        "engine_runner", "train", "--data", "x.txt", "--optimizer", "rmsprop"
    };
    char* beta1_too_high[] = {
        "engine_runner", "train", "--data", "x.txt", "--beta1", "1.0"
    };
    char* beta1_zero[] = {
        "engine_runner", "train", "--data", "x.txt", "--beta1", "0.0"
    };
    char* beta2_too_high[] = {
        "engine_runner", "train", "--data", "x.txt", "--beta2", "1.5"
    };
    char* eps_zero[] = {
        "engine_runner", "train", "--data", "x.txt", "--eps", "0.0"
    };

    ml_cli_config cfg;

    if (ml_cli_parse(6, unknown_optimizer, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(6, beta1_too_high, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(6, beta1_zero, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(6, beta2_too_high, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(6, eps_zero, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_invalid_args(void) {
    char* huge_lr[] = {"engine_runner", "train", "--data", "x.txt", "--lr", "1e300"};
    char* tiny_lr[] = {"engine_runner", "train", "--data", "x.txt", "--lr", "1e-300"};
    char* tiny_eps[] = {"engine_runner", "train", "--data", "x.txt", "--optimizer", "adam", "--eps", "1e-300"};
    char* rounded_beta[] = {"engine_runner", "train", "--data", "x.txt", "--optimizer", "adam", "--beta1", "0.999999999"};
    char* missing_data[] = {"engine_runner", "train"};
    char* bad_steps[] = {"engine_runner", "train", "--data", "x.txt", "--steps", "0"};
    char* unknown_flag[] = {"engine_runner", "train", "--data", "x.txt", "--bad", "1"};
    char* negative_seed[] = {"engine_runner", "train", "--data", "x.txt", "--seed", "-1"};
    char* spaced_negative_seed[] = {"engine_runner", "train", "--data", "x.txt", "--seed", " -1"};
    char* nan_lr[] = {"engine_runner", "train", "--data", "x.txt", "--lr", "nan"};
    char* inf_beta1[] = {"engine_runner", "train", "--data", "x.txt", "--beta1", "inf"};
    char* nan_eps[] = {"engine_runner", "train", "--data", "x.txt", "--eps", "nan"};
    char* inf_temp[] = {"engine_runner", "infer", "--ckpt", "x.bin", "--prompt", "x", "--temp", "inf"};

    ml_cli_config cfg;

    if (ml_cli_parse(6, huge_lr, &cfg) != ML_STATUS_INVALID_ARGUMENT ||
        ml_cli_parse(6, tiny_lr, &cfg) != ML_STATUS_INVALID_ARGUMENT ||
        ml_cli_parse(8, tiny_eps, &cfg) != ML_STATUS_INVALID_ARGUMENT ||
        ml_cli_parse(8, rounded_beta, &cfg) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(2, missing_data, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(6, bad_steps, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(6, unknown_flag, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(6, negative_seed, &cfg) == ML_STATUS_OK ||
        ml_cli_parse(6, spaced_negative_seed, &cfg) == ML_STATUS_OK ||
        ml_cli_parse(6, nan_lr, &cfg) == ML_STATUS_OK ||
        ml_cli_parse(6, inf_beta1, &cfg) == ML_STATUS_OK ||
        ml_cli_parse(6, nan_eps, &cfg) == ML_STATUS_OK ||
        ml_cli_parse(8, inf_temp, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_arch_default_is_mlp(void) {
    char* smoke_argv[] = {"engine_runner"};
    char* train_argv[] = {"engine_runner", "train", "--data", "x"};
    char* infer_argv[] = {"engine_runner", "infer", "--ckpt", "x", "--prompt", "y"};
    ml_cli_config cfg;

    if (ml_cli_parse(1, smoke_argv, &cfg) != ML_STATUS_OK || cfg.arch != ML_CLI_ARCH_MLP) {
        return ML_STATUS_ERROR;
    }

    /* Omitting --arch must leave every other field at exactly the same
     * defaults as before --arch existed (byte-for-byte behavioral
     * equivalence with the pre-TR2 MLP-only CLI, per the roadmap's
     * required verification for this milestone). */
    if (ml_cli_parse(4, train_argv, &cfg) != ML_STATUS_OK || cfg.arch != ML_CLI_ARCH_MLP ||
        cfg.seed != 1337ULL || cfg.steps != 1000 || cfg.batch != 16 || cfg.ctx != 8 ||
        cfg.d_embed != 16 || cfg.h_dim != 64) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(6, infer_argv, &cfg) != ML_STATUS_OK || cfg.arch != ML_CLI_ARCH_MLP) {
        return ML_STATUS_ERROR;
    }

    /* New transformer-only fields still get well-defined defaults even
     * though arch is mlp and they go unused. */
    if (cfg.n_layers != 2 || cfg.n_heads != 1 || cfg.d_model != 16 ||
        cfg.d_ff != 64 || cfg.max_seq_len != 8) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_arch_parses_transformer_in_train_and_infer(void) {
    char* train_argv[] = {
        "engine_runner", "train", "--data", "x", "--arch", "transformer",
        "--n_layers", "3", "--n_heads", "4", "--d_model", "32",
        "--d_ff", "128", "--max_seq_len", "64"
    };
    char* infer_argv[] = {"engine_runner", "infer", "--ckpt", "x", "--prompt", "y", "--arch", "transformer"};
    ml_cli_config cfg;

    if (ml_cli_parse((int)(sizeof(train_argv) / sizeof(train_argv[0])), train_argv, &cfg) != ML_STATUS_OK ||
        cfg.arch != ML_CLI_ARCH_TRANSFORMER) {
        return ML_STATUS_ERROR;
    }

    if (cfg.n_layers != 3 || cfg.n_heads != 4 || cfg.d_model != 32 ||
        cfg.d_ff != 128 || cfg.max_seq_len != 64) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(8, infer_argv, &cfg) != ML_STATUS_OK || cfg.arch != ML_CLI_ARCH_TRANSFORMER) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_arch_rejects_unknown_value(void) {
    char* train_argv[] = {"engine_runner", "train", "--data", "x", "--arch", "bogus"};
    char* infer_argv[] = {"engine_runner", "infer", "--ckpt", "x", "--prompt", "y", "--arch", "bogus"};
    char* missing_value[] = {"engine_runner", "train", "--data", "x", "--arch"};
    ml_cli_config cfg;

    if (ml_cli_parse(6, train_argv, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(7, infer_argv, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_cli_parse(5, missing_value, &cfg) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_transformer_shape_fields_reject_invalid(void) {
    char* flags[] = {"--n_layers", "--n_heads", "--d_model", "--d_ff", "--max_seq_len"};
    char* train_argv[] = {"engine_runner", "train", "--data", "x", "--n_layers", "0"};
    char* nondivisible_argv[] = {
        "engine_runner", "train", "--data", "x", "--arch", "transformer",
        "--d_model", "16", "--n_heads", "3"
    };
    size_t i;
    ml_cli_config cfg;

    for (i = 0; i < sizeof(flags) / sizeof(flags[0]); ++i) {
        train_argv[4] = flags[i];
        train_argv[5] = "0";
        if (ml_cli_parse(6, train_argv, &cfg) == ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        train_argv[5] = "-1";
        if (ml_cli_parse(6, train_argv, &cfg) == ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        train_argv[5] = "1";
        if (ml_cli_parse(6, train_argv, &cfg) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }
    }

    return ml_cli_parse((int)(sizeof(nondivisible_argv) / sizeof(nondivisible_argv[0])),
                        nondivisible_argv, &cfg) == ML_STATUS_INVALID_ARGUMENT
               ? ML_STATUS_OK
               : ML_STATUS_ERROR;
}

static ml_status ml_cli_test_arch_to_string(void) {
    if (strcmp(ml_cli_arch_to_string(ML_CLI_ARCH_MLP), "mlp") != 0 ||
        strcmp(ml_cli_arch_to_string(ML_CLI_ARCH_TRANSFORMER), "transformer") != 0) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status ml_cli_test_mode_and_range_boundaries(void) {
    char* flags[] = {"--batch", "--ctx", "--d_embed", "--h_dim", "--lr",
                     "--eval_every", "--save_every"};
    char* infer[] = {"runner", "infer", "--ckpt", "x", "--prompt", "abc", "--topk", "257"};
    char* train[] = {"runner", "train", "--data", "x", "--seed", "4294967296"};
    ml_cli_config cfg;
    size_t i;
    if (ml_cli_parse(8, infer, &cfg) != ML_STATUS_INVALID_ARGUMENT ||
        ml_cli_parse(6, train, &cfg) != ML_STATUS_INVALID_ARGUMENT) return ML_STATUS_ERROR;
    infer[7] = "256";
    train[5] = "4294967295";
    if (ml_cli_parse(8, infer, &cfg) != ML_STATUS_OK ||
        ml_cli_parse(6, train, &cfg) != ML_STATUS_OK) return ML_STATUS_ERROR;
    infer[6] = "--seed";
    infer[7] = "4294967297";
    if (ml_cli_parse(8, infer, &cfg) != ML_STATUS_INVALID_ARGUMENT) return ML_STATUS_ERROR;
    for (i = 0; i < sizeof(flags) / sizeof(flags[0]); ++i) {
        infer[6] = flags[i];
        infer[7] = "1";
        if (ml_cli_parse(8, infer, &cfg) != ML_STATUS_INVALID_ARGUMENT) return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status ml_cli_test_manifest_selection(void) {
    char* manifest[] = {"runner", "train", "--manifest", "accepted.tezm"};
    char* both[] = {"runner", "train", "--data", "raw.bin",
                    "--manifest", "accepted.tezm"};
    char* duplicate[] = {"runner", "train", "--manifest", "a.tezm",
                         "--manifest", "b.tezm"};
    ml_cli_config cfg;
    if (ml_cli_parse(4, manifest, &cfg) != ML_STATUS_OK ||
        cfg.data_path != NULL || cfg.manifest_path == NULL ||
        strcmp(cfg.manifest_path, "accepted.tezm") != 0 ||
        ml_cli_parse(6, both, &cfg) != ML_STATUS_INVALID_ARGUMENT ||
        ml_cli_parse(6, duplicate, &cfg) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status ml_cli_test_explicit_test_mode(void) {
    char* valid[] = {"runner", "test", "--manifest", "accepted.tezm",
                     "--ckpt", "model.ckpt", "--batch", "2"};
    char* raw[] = {"runner", "test", "--data", "raw.bin",
                   "--ckpt", "model.ckpt"};
    char* missing_checkpoint[] = {"runner", "test", "--manifest",
                                  "accepted.tezm"};
    char* missing_manifest[] = {"runner", "test", "--ckpt", "model.ckpt"};
    ml_cli_config cfg;

    if (ml_cli_parse((int)(sizeof(valid) / sizeof(valid[0])), valid, &cfg) !=
            ML_STATUS_OK ||
        cfg.mode != ML_CLI_MODE_TEST || cfg.data_path != NULL ||
        cfg.manifest_path == NULL || cfg.ckpt_path == NULL || cfg.batch != 2 ||
        strcmp(ml_cli_mode_to_string(cfg.mode), "test") != 0 ||
        ml_cli_parse((int)(sizeof(raw) / sizeof(raw[0])), raw, &cfg) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_cli_parse((int)(sizeof(missing_checkpoint) /
                           sizeof(missing_checkpoint[0])),
                     missing_checkpoint, &cfg) != ML_STATUS_INVALID_ARGUMENT ||
        ml_cli_parse((int)(sizeof(missing_manifest) /
                           sizeof(missing_manifest[0])),
                     missing_manifest, &cfg) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

ml_status ml_run_cli_tests(void) {
    ml_print_test_header("Running ml_cli tests...");
    if (ml_cli_test_mode_and_range_boundaries() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli mode and range boundaries", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_defaults() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli defaults", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_help() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli help", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_train_parse() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli train parse", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_manifest_selection() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli manifest selection", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_explicit_test_mode() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli explicit test mode", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_infer_parse() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli infer parse", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_train_optimizer_defaults() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli train optimizer defaults", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_train_adam_flags() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli train adam flags", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_arch_default_is_mlp() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli arch default is mlp", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_arch_parses_transformer_in_train_and_infer() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli arch parses transformer in train and infer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_arch_rejects_unknown_value() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli arch rejects unknown value", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_transformer_shape_fields_reject_invalid() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli transformer shape fields reject invalid", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_arch_to_string() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli arch to string", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_train_optimizer_rejects_invalid() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli train optimizer rejects invalid", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (ml_cli_test_invalid_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_cli invalid args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("ml_cli tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
