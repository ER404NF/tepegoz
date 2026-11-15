#include "ml_cli.h"
#include "ml_console.h"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ML_CLI_DEFAULT_SEED 1337ULL
#define ML_CLI_DEFAULT_STEPS 1000
#define ML_CLI_DEFAULT_BATCH 16
#define ML_CLI_DEFAULT_CTX 8
#define ML_CLI_DEFAULT_D_EMBED 16
#define ML_CLI_DEFAULT_H_DIM 64
#define ML_CLI_DEFAULT_LR 0.01
#define ML_CLI_DEFAULT_EVAL_EVERY 100
#define ML_CLI_DEFAULT_SAVE_EVERY 500
#define ML_CLI_DEFAULT_TEMP 1.0
#define ML_CLI_DEFAULT_TOPK 0
#define ML_CLI_DEFAULT_OPTIMIZER ML_CLI_OPTIMIZER_SGD
#define ML_CLI_DEFAULT_BETA1 0.9
#define ML_CLI_DEFAULT_BETA2 0.999
#define ML_CLI_DEFAULT_EPS 1e-8
#define ML_CLI_DEFAULT_ARCH ML_CLI_ARCH_MLP
#define ML_CLI_DEFAULT_N_LAYERS 2
#define ML_CLI_DEFAULT_N_HEADS 1
#define ML_CLI_DEFAULT_D_MODEL 16
#define ML_CLI_DEFAULT_D_FF 64
#define ML_CLI_DEFAULT_MAX_SEQ_LEN 8

static int ml_cli_positive_float(double value) {
    /* Check the range before casting; out-of-range double-to-float
     * conversions must not be used as a validation mechanism. */
    return isfinite(value) && value > 0.0 && value <= FLT_MAX && (float)value > 0.0f;
}

ml_status ml_cli_validate_training_numeric(const ml_cli_config* cfg) {
    if (cfg == NULL || !ml_cli_positive_float(cfg->lr) ||
        (cfg->optimizer != ML_CLI_OPTIMIZER_SGD && cfg->optimizer != ML_CLI_OPTIMIZER_ADAM)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (cfg->optimizer == ML_CLI_OPTIMIZER_ADAM &&
        (!ml_cli_positive_float(cfg->eps) || !ml_cli_positive_float(cfg->beta1) ||
         !ml_cli_positive_float(cfg->beta2) || (float)cfg->beta1 >= 1.0f || (float)cfg->beta2 >= 1.0f)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    return ML_STATUS_OK;
}

static int ml_cli_is_flag(const char* arg, const char* flag) {
    return arg != NULL && flag != NULL && strcmp(arg, flag) == 0;
}

static int ml_cli_has_value(int argc, int index) {
    return index + 1 < argc;
}

static ml_status ml_cli_parse_int_value(const char* text, int min_value, int* out_value) {
    char* end = NULL;
    long value;

    if (text == NULL || out_value == NULL || text[0] < '0' || text[0] > '9') {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    errno = 0;
    value = strtol(text, &end, 10);

    if (errno != 0 || end == text || *end != '\0') {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (value < min_value || value > INT_MAX) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    *out_value = (int)value;
    return ML_STATUS_OK;
}

static ml_status ml_cli_parse_ull_value(const char* text,
                                        unsigned long long min_value,
                                        unsigned long long* out_value) {
    char* end = NULL;
    unsigned long long value;

    if (text == NULL || out_value == NULL || text[0] < '0' || text[0] > '9') {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    errno = 0;
    value = strtoull(text, &end, 10);

    if (errno != 0 || end == text || *end != '\0') {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (value < min_value || value > UINT32_MAX) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    *out_value = value;
    return ML_STATUS_OK;
}

static ml_status ml_cli_parse_double_value(const char* text,
                                           double min_value,
                                           int allow_zero,
                                           double* out_value) {
    char* end = NULL;
    double value;

    if (text == NULL || out_value == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    errno = 0;
    value = strtod(text, &end);

    if (errno != 0 || end == text || *end != '\0' || !isfinite(value)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (allow_zero) {
        if (value < min_value) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    } else {
        if (value <= min_value) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    *out_value = value;
    return ML_STATUS_OK;
}

static ml_status ml_cli_parse_common_option(int argc,
                                            char** argv,
                                            int* index,
                                            ml_cli_config* cfg,
                                            int* handled) {
    const char* arg;

    if (argv == NULL || index == NULL || cfg == NULL || handled == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    arg = argv[*index];
    *handled = 1;

    if (ml_cli_is_flag(arg, "--seed")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_ull_value(argv[*index], 1ULL, &cfg->seed);
    }

    if (ml_cli_is_flag(arg, "--steps")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->steps);
    }

    if (ml_cli_is_flag(arg, "--arch")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;

        if (ml_cli_is_flag(argv[*index], "mlp")) {
            cfg->arch = ML_CLI_ARCH_MLP;
        } else if (ml_cli_is_flag(argv[*index], "transformer")) {
            cfg->arch = ML_CLI_ARCH_TRANSFORMER;
        } else {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        return ML_STATUS_OK;
    }

    if (cfg->mode != ML_CLI_MODE_TRAIN && cfg->mode != ML_CLI_MODE_TEST) {
        *handled = 0;
        return ML_STATUS_OK;
    }

    if (ml_cli_is_flag(arg, "--batch")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->batch);
    }

    if (ml_cli_is_flag(arg, "--ctx")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->ctx);
    }

    if (ml_cli_is_flag(arg, "--d_embed")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->d_embed);
    }

    if (ml_cli_is_flag(arg, "--h_dim")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->h_dim);
    }

    if (ml_cli_is_flag(arg, "--lr")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_double_value(argv[*index], 0.0, 0, &cfg->lr);
    }

    if (ml_cli_is_flag(arg, "--eval_every")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->eval_every);
    }

    if (ml_cli_is_flag(arg, "--save_every")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->save_every);
    }

    if (ml_cli_is_flag(arg, "--n_layers")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->n_layers);
    }

    if (ml_cli_is_flag(arg, "--n_heads")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->n_heads);
    }

    if (ml_cli_is_flag(arg, "--d_model")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->d_model);
    }

    if (ml_cli_is_flag(arg, "--d_ff")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->d_ff);
    }

    if (ml_cli_is_flag(arg, "--max_seq_len")) {
        if (!ml_cli_has_value(argc, *index)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        *index += 1;
        return ml_cli_parse_int_value(argv[*index], 1, &cfg->max_seq_len);
    }

    *handled = 0;
    return ML_STATUS_OK;
}

void ml_cli_config_set_defaults(ml_cli_config* cfg) {
    if (cfg == NULL) {
        return;
    }

    cfg->mode = ML_CLI_MODE_SMOKE;
    cfg->arch = ML_CLI_DEFAULT_ARCH;
    cfg->data_path = NULL;
    cfg->manifest_path = NULL;
    cfg->ckpt_path = NULL;
    cfg->prompt = NULL;
    cfg->seed = ML_CLI_DEFAULT_SEED;
    cfg->steps = ML_CLI_DEFAULT_STEPS;
    cfg->batch = ML_CLI_DEFAULT_BATCH;
    cfg->ctx = ML_CLI_DEFAULT_CTX;
    cfg->d_embed = ML_CLI_DEFAULT_D_EMBED;
    cfg->h_dim = ML_CLI_DEFAULT_H_DIM;
    cfg->lr = ML_CLI_DEFAULT_LR;
    cfg->eval_every = ML_CLI_DEFAULT_EVAL_EVERY;
    cfg->save_every = ML_CLI_DEFAULT_SAVE_EVERY;
    cfg->temp = ML_CLI_DEFAULT_TEMP;
    cfg->topk = ML_CLI_DEFAULT_TOPK;

    cfg->optimizer = ML_CLI_DEFAULT_OPTIMIZER;
    cfg->beta1 = ML_CLI_DEFAULT_BETA1;
    cfg->beta2 = ML_CLI_DEFAULT_BETA2;
    cfg->eps = ML_CLI_DEFAULT_EPS;

    cfg->n_layers = ML_CLI_DEFAULT_N_LAYERS;
    cfg->n_heads = ML_CLI_DEFAULT_N_HEADS;
    cfg->d_model = ML_CLI_DEFAULT_D_MODEL;
    cfg->d_ff = ML_CLI_DEFAULT_D_FF;
    cfg->max_seq_len = ML_CLI_DEFAULT_MAX_SEQ_LEN;
}

ml_status ml_cli_parse(int argc, char** argv, ml_cli_config* out_cfg) {
    int i;
    ml_cli_config cfg;

    if (argc < 0 || argv == NULL || out_cfg == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ml_cli_config_set_defaults(&cfg);

    if (argc <= 1) {
        *out_cfg = cfg;
        return ML_STATUS_OK;
    }

    if (ml_cli_is_flag(argv[1], "--help") || ml_cli_is_flag(argv[1], "help")) {
        cfg.mode = ML_CLI_MODE_HELP;
        *out_cfg = cfg;
        return argc == 2 ? ML_STATUS_OK : ML_STATUS_INVALID_ARGUMENT;
    }

    if (ml_cli_is_flag(argv[1], "smoke")) {
        cfg.mode = ML_CLI_MODE_SMOKE;
        *out_cfg = cfg;
        return argc == 2 ? ML_STATUS_OK : ML_STATUS_INVALID_ARGUMENT;
    }

    if (ml_cli_is_flag(argv[1], "version")) {
        cfg.mode = ML_CLI_MODE_VERSION;
        *out_cfg = cfg;
        return argc == 2 ? ML_STATUS_OK : ML_STATUS_INVALID_ARGUMENT;
    }

    if (ml_cli_is_flag(argv[1], "train") || ml_cli_is_flag(argv[1], "test")) {
        cfg.mode = ml_cli_is_flag(argv[1], "train") ?
                   ML_CLI_MODE_TRAIN : ML_CLI_MODE_TEST;

        for (i = 2; i < argc; i++) {
            int handled = 0;
            ml_status status = ml_cli_parse_common_option(argc, argv, &i, &cfg, &handled);

            if (status != ML_STATUS_OK) {
                return status;
            }

            if (handled) {
                continue;
            }

            if (ml_cli_is_flag(argv[i], "--data")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                if (cfg.data_path != NULL || cfg.manifest_path != NULL) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
                cfg.data_path = argv[i];
            } else if (ml_cli_is_flag(argv[i], "--manifest")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
                i += 1;
                if (cfg.data_path != NULL || cfg.manifest_path != NULL) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
                cfg.manifest_path = argv[i];
            } else if (ml_cli_is_flag(argv[i], "--ckpt")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                cfg.ckpt_path = argv[i];
            } else if (ml_cli_is_flag(argv[i], "--optimizer")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;

                if (ml_cli_is_flag(argv[i], "sgd")) {
                    cfg.optimizer = ML_CLI_OPTIMIZER_SGD;
                } else if (ml_cli_is_flag(argv[i], "adam")) {
                    cfg.optimizer = ML_CLI_OPTIMIZER_ADAM;
                } else {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
            } else if (ml_cli_is_flag(argv[i], "--beta1")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                status = ml_cli_parse_double_value(argv[i], 0.0, 0, &cfg.beta1);

                if (status != ML_STATUS_OK || !(cfg.beta1 < 1.0)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
            } else if (ml_cli_is_flag(argv[i], "--beta2")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                status = ml_cli_parse_double_value(argv[i], 0.0, 0, &cfg.beta2);

                if (status != ML_STATUS_OK || !(cfg.beta2 < 1.0)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
            } else if (ml_cli_is_flag(argv[i], "--eps")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                status = ml_cli_parse_double_value(argv[i], 0.0, 0, &cfg.eps);

                if (status != ML_STATUS_OK) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
            } else {
                return ML_STATUS_INVALID_ARGUMENT;
            }
        }

        if ((cfg.data_path == NULL) == (cfg.manifest_path == NULL) ||
            (cfg.mode == ML_CLI_MODE_TEST &&
             (cfg.data_path != NULL || cfg.ckpt_path == NULL)) ||
            ml_cli_validate_training_numeric(&cfg) != ML_STATUS_OK ||
            (cfg.arch == ML_CLI_ARCH_TRANSFORMER &&
             cfg.d_model % cfg.n_heads != 0)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }

        *out_cfg = cfg;
        return ML_STATUS_OK;
    }

    if (ml_cli_is_flag(argv[1], "infer")) {
        cfg.mode = ML_CLI_MODE_INFER;

        for (i = 2; i < argc; i++) {
            int handled = 0;
            ml_status status = ml_cli_parse_common_option(argc, argv, &i, &cfg, &handled);

            if (status != ML_STATUS_OK) {
                return status;
            }

            if (handled) {
                continue;
            }

            if (ml_cli_is_flag(argv[i], "--ckpt")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                cfg.ckpt_path = argv[i];
            } else if (ml_cli_is_flag(argv[i], "--prompt")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                cfg.prompt = argv[i];
            } else if (ml_cli_is_flag(argv[i], "--temp")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                status = ml_cli_parse_double_value(argv[i], 0.0, 0, &cfg.temp);

                if (status != ML_STATUS_OK) {
                    return status;
                }
            } else if (ml_cli_is_flag(argv[i], "--topk")) {
                if (!ml_cli_has_value(argc, i)) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }

                i += 1;
                status = ml_cli_parse_int_value(argv[i], 0, &cfg.topk);

                if (status != ML_STATUS_OK) {
                    return status;
                }
            } else {
                return ML_STATUS_INVALID_ARGUMENT;
            }
        }

        if (cfg.ckpt_path == NULL || cfg.prompt == NULL || cfg.topk > 256) {
            return ML_STATUS_INVALID_ARGUMENT;
        }

        *out_cfg = cfg;
        return ML_STATUS_OK;
    }

    return ML_STATUS_INVALID_ARGUMENT;
}

const char* ml_cli_mode_to_string(ml_cli_mode mode) {
    switch (mode) {
        case ML_CLI_MODE_SMOKE:
            return "smoke";
        case ML_CLI_MODE_VERSION:
            return "version";
        case ML_CLI_MODE_HELP:
            return "help";
        case ML_CLI_MODE_TRAIN:
            return "train";
        case ML_CLI_MODE_INFER:
            return "infer";
        case ML_CLI_MODE_TEST:
            return "test";
        default:
            return "unknown";
    }
}

const char* ml_cli_arch_to_string(ml_cli_arch arch) {
    switch (arch) {
        case ML_CLI_ARCH_MLP:
            return "mlp";
        case ML_CLI_ARCH_TRANSFORMER:
            return "transformer";
        default:
            return "unknown";
    }
}

const char* ml_cli_optimizer_to_string(ml_cli_optimizer optimizer) {
    switch (optimizer) {
        case ML_CLI_OPTIMIZER_SGD:
            return "sgd";
        case ML_CLI_OPTIMIZER_ADAM:
            return "adam";
        default:
            return "unknown";
    }
}

void ml_cli_print_usage(const char* program_name) {
    const char* name = program_name != NULL ? program_name : "engine_runner";

    printf("Usage:\n");
    printf("  %s                         -> run smoke path\n", name);
    printf("  %s smoke                   -> run smoke path\n", name);
    printf("  %s version                 -> print version only\n", name);
    printf("  %s --help                  -> print this help\n", name);
    printf("  %s train (--data PATH | --manifest PATH) [options]\n", name);
    printf("  %s test --manifest PATH --ckpt PATH [options]\n", name);
    printf("  %s infer --ckpt PATH --prompt TEXT [options]\n", name);
    printf("\n");
    printf("Train/test options:\n");
    printf("  --data PATH      legacy raw-file dataset\n");
    printf("  --manifest PATH  canonical accepted TEZM dataset\n");
    printf("                   required by test; --data is train-only\n");
    printf("  --seed N\n");
    printf("  --steps N\n");
    printf("  --arch mlp|transformer (default mlp)\n");
    printf("  --batch N\n");
    printf("  --ctx N\n");
    printf("  --d_embed N\n");
    printf("  --h_dim N\n");
    printf("  --lr X\n");
    printf("  --eval_every N\n");
    printf("  --save_every N\n");
    printf("  --ckpt PATH\n");
    printf("  --optimizer sgd|adam (default sgd)\n");
    printf("  --beta1 X   (adam only, default 0.9)\n");
    printf("  --beta2 X   (adam only, default 0.999)\n");
    printf("  --eps X     (adam only, default 1e-8)\n");
    printf("  --n_layers N    (transformer arch only, default 2)\n");
    printf("  --n_heads N     (transformer arch only, default 1; must divide d_model)\n");
    printf("  --d_model N     (transformer arch only, default 16)\n");
    printf("  --d_ff N        (transformer arch only, default 64)\n");
    printf("  --max_seq_len N (transformer arch only, default 8)\n");
    printf("\n");
    printf("Infer options:\n");
    printf("  --seed N\n");
    printf("  --steps N\n");
    printf("  --arch mlp|transformer (default mlp)\n");
    printf("  Context length comes from the checkpoint.\n");
    printf("  --temp X\n");
    printf("  --topk N (0..256; 0 is unrestricted)\n");
    printf("  Seeds must be in 1..4294967295 in either mode.\n");
}

void ml_cli_print_config(const ml_cli_config* cfg) {
    if (cfg == NULL) {
        return;
    }

    printf("Resolved config:\n");
    printf("  mode: %s\n", ml_cli_mode_to_string(cfg->mode));
    printf("  arch: %s\n", ml_cli_arch_to_string(cfg->arch));
    printf("  data_path: %s\n", cfg->data_path != NULL ? cfg->data_path : "(null)");
    printf("  manifest_path: %s\n",
           cfg->manifest_path != NULL ? cfg->manifest_path : "(null)");
    printf("  ckpt_path: %s\n", cfg->ckpt_path != NULL ? cfg->ckpt_path : "(null)");
    printf("  prompt: ");
    if (cfg->prompt != NULL) ml_print_escaped_bytes((const uint8_t*)cfg->prompt, strlen(cfg->prompt));
    else printf("(null)");
    putchar('\n');
    printf("  seed: %llu\n", cfg->seed);
    printf("  steps: %d\n", cfg->steps);
    if (cfg->mode == ML_CLI_MODE_INFER) {
        printf("  ctx: from checkpoint\n");
        printf("  temp: %.17g\n", cfg->temp);
        printf("  topk: %d\n", cfg->topk);
        return;
    }
    printf("  batch: %d\n", cfg->batch);
    printf("  ctx: %d\n", cfg->ctx);
    printf("  d_embed: %d\n", cfg->d_embed);
    printf("  h_dim: %d\n", cfg->h_dim);
    printf("  lr: %.17g\n", cfg->lr);
    printf("  eval_every: %d\n", cfg->eval_every);
    printf("  save_every: %d\n", cfg->save_every);
    printf("  temp: %.17g\n", cfg->temp);
    printf("  topk: %d\n", cfg->topk);
    printf("  optimizer: %s\n", ml_cli_optimizer_to_string(cfg->optimizer));
    printf("  beta1: %.17g\n", cfg->beta1);
    printf("  beta2: %.17g\n", cfg->beta2);
    printf("  eps: %.17g\n", cfg->eps);
    printf("  n_layers: %d\n", cfg->n_layers);
    printf("  n_heads: %d\n", cfg->n_heads);
    printf("  d_model: %d\n", cfg->d_model);
    printf("  d_ff: %d\n", cfg->d_ff);
    printf("  max_seq_len: %d\n", cfg->max_seq_len);
}
