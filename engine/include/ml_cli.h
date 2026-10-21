#ifndef ML_CLI_H
#define ML_CLI_H

#include "ml_status.h"

/*
 * Runtime modes supported by the console runner.
 * Train and infer dispatch to either the preserved MLP pipeline or the
 * decoder-only transformer pipeline selected by --arch.
 */
typedef enum {
    ML_CLI_MODE_SMOKE = 0,
    ML_CLI_MODE_VERSION = 1,
    ML_CLI_MODE_HELP = 2,
    ML_CLI_MODE_TRAIN = 3,
    ML_CLI_MODE_INFER = 4
} ml_cli_mode;

/*
 * Model architecture selection (roadmap milestone TR2). Defaults to MLP so
 * omitting --arch is byte-for-byte equivalent to every behavior that
 * existed before this option was introduced. Selecting TRANSFORMER is
 * accepted at the CLI/config level and has dedicated train and inference
 * dispatch; it never silently falls through to the MLP pipeline.
 */
typedef enum {
    ML_CLI_ARCH_MLP = 0,
    ML_CLI_ARCH_TRANSFORMER = 1
} ml_cli_arch;

/*
 * Training optimizer choice. Only meaningful for ML_CLI_MODE_TRAIN --
 * --optimizer, --beta1, --beta2, --eps are parsed only in the train
 * branch, not via the shared common-option parser, since infer mode does
 * no training and these flags don't apply there.
 */
typedef enum {
    ML_CLI_OPTIMIZER_SGD = 0,
    ML_CLI_OPTIMIZER_ADAM = 1
} ml_cli_optimizer;

typedef struct {
    ml_cli_mode mode;
    ml_cli_arch arch;

    const char* data_path;
    const char* ckpt_path;
    const char* prompt;

    unsigned long long seed; /* Supported range: 1..UINT32_MAX. */
    int steps;
    int batch;
    int ctx;
    int d_embed;
    int h_dim;
    double lr;
    int eval_every;
    int save_every;
    double temp;
    int topk;

    ml_cli_optimizer optimizer;
    double beta1;
    double beta2;
    double eps;

    /*
     * Transformer-only shape fields (roadmap milestone TR2/TR3), parsed and
     * validated in train mode the same way ctx/d_embed/h_dim are, but only
     * consumed once arch == ML_CLI_ARCH_TRANSFORMER and a transformer model
     * is actually constructed (TR3+). n_heads is not a CLI-exposed field:
     * it is fixed at 1 (single-head attention) until roadmap milestone
     * TR10 introduces multi-head support.
     */
    int n_layers;
    int d_model;
    int d_ff;
    int max_seq_len;
} ml_cli_config;

const char* ml_cli_arch_to_string(ml_cli_arch arch);
const char* ml_cli_optimizer_to_string(ml_cli_optimizer optimizer);

void ml_cli_config_set_defaults(ml_cli_config* cfg);

ml_status ml_cli_parse(int argc, char** argv, ml_cli_config* out_cfg);

/* Validate the selected optimizer's numeric values in float execution
 * precision. SGD ignores unused Adam settings. No caller state is changed. */
ml_status ml_cli_validate_training_numeric(const ml_cli_config* cfg);

const char* ml_cli_mode_to_string(ml_cli_mode mode);

void ml_cli_print_usage(const char* program_name);
void ml_cli_print_config(const ml_cli_config* cfg);

#endif
