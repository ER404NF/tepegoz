#ifndef ML_TRANSFORMER_TRAIN_H
#define ML_TRANSFORMER_TRAIN_H

#include "ml_cli.h"
#include "ml_rng.h"
#include "ml_status.h"
#include "ml_transformer.h"
#include "top_dataset.h"

typedef struct {
    top_dataset dataset;
    ml_rng train_rng;
    ml_rng eval_rng;
    ml_transformer model;
    ml_transformer_gradients gradients;
    ml_transformer_adam_state adam;
    ml_transformer_workspace workspace;
    uint8_t* batch_tokens;
    uint8_t* batch_targets;
    mat_t dlogits;
    size_t batch_token_count;
    uint64_t completed_steps;
    size_t checkpoint_saves;
    size_t checkpoint_save_failures;
} ml_transformer_train_context;

void ml_transformer_train_context_set_empty(ml_transformer_train_context* context);

/*
 * Build a complete training context transactionally.
 *
 * context must be either in the exact empty state produced by
 * ml_transformer_train_context_set_empty/free, or own a complete context from
 * an earlier successful setup. On success, any earlier owned context is freed
 * and atomically replaced. On every failure, the caller's context, including
 * all ownership, RNG state, and progress counters, is unchanged.
 */
ml_status ml_transformer_train_setup(ml_transformer_train_context* context,
                                     const ml_cli_config* config);
ml_status ml_transformer_train_step(ml_transformer_train_context* context,
                                    const ml_cli_config* config,
                                    f32* out_loss);
ml_status ml_transformer_eval_loss(ml_transformer_train_context* context,
                                   const ml_cli_config* config,
                                   f32* out_loss);
/* Evaluate only the manifest-defined TEST partition; no optimizer update. */
ml_status ml_transformer_test_loss(ml_transformer_train_context* context,
                                   const ml_cli_config* config,
                                   f32* out_loss);
ml_status ml_transformer_train_run(ml_transformer_train_context* context,
                                   const ml_cli_config* config,
                                   f32* out_loss);
/* Free an exact-empty or successfully initialized context; NULL is a no-op. */
void ml_transformer_train_context_free(ml_transformer_train_context* context);

#endif
