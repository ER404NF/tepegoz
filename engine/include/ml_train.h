#ifndef ML_TRAIN_H
#define ML_TRAIN_H

#include "ml_cli.h"
#include "ml_model.h"
#include "ml_rng.h"
#include "ml_status.h"
#include "top_dataset.h"

/*
 * Fraction of the dataset used for training; the remainder is held out
 * for validation-loss reporting. Not exposed as a CLI flag (no user need
 * for it yet), fixed here as a documented default.
 */
#define ML_TRAIN_DEFAULT_TRAIN_FRACTION 0.9

/*
 * Owns everything needed to run a training loop: the loaded dataset,
 * independent training and evaluation RNG streams, the model being trained,
 * and (only when cfg->optimizer selects Adam) its optimizer state. train_rng
 * drives weight initialization and training-batch sampling; eval_rng drives
 * validation-batch sampling only, so changing eval cadence cannot change the
 * trained parameters. adam is left empty (unallocated) when the optimizer is
 * SGD -- SGD needs no persistent per-parameter state, so nothing is wasted.
 */
typedef struct {
    top_dataset dataset;
    ml_rng train_rng;
    ml_rng eval_rng;
    ml_model model;
    ml_adam_state adam;
    /* Reset on each validated run; failed saves do not stop training. */
    size_t checkpoint_saves;
    size_t checkpoint_save_failures;
    uint64_t completed_steps;
} ml_train_context;

/*
 * Full-state checkpoint helpers. Restore requires an already-valid context
 * with model/Adam allocation matching cfg. It validates the complete extension
 * before mutation; every failure leaves model, optimizer, RNGs, and progress
 * unchanged. Extensions v1/v2 migrate only for legacy two-way raw datasets.
 * New saves write v3 with tokenizer, exact split sizes, and optional manifest
 * identity; resume requires all of them to match.
 */
ml_status ml_train_save_checkpoint(const ml_train_context* tc, const ml_cli_config* cfg, const char* path);
ml_status ml_train_restore_checkpoint(ml_train_context* tc, const ml_cli_config* cfg,
                                      const void* extension, size_t extension_bytes);

void ml_train_context_set_empty(ml_train_context* tc);

/*
 * Load the dataset from cfg->data_path, split it train/validation, seed
 * independent training/evaluation RNG streams from cfg->seed, and obtain a
 * model sized from
 * cfg->ctx/d_embed/h_dim -- either fresh-initialized, or resumed from an
 * existing checkpoint.
 *
 * Resume policy: a full-state training checkpoint restores model parameters,
 * Adam moments/step, both RNG positions, and completed_steps. Dataset content,
 * shape, seed, optimizer settings, batch size and eval/save cadence must match.
 * cfg->steps is the number of ADDITIONAL steps to run. Cadence uses global
 * completed_steps. Model-only files are explicit warm starts with a stderr
 * warning; their absent optimizer/RNG/progress state cannot be reconstructed.
 * No checkpoint path, or ENOENT, starts a new model. Other I/O errors abort.
 *
 * Rules:
 * - tc and cfg must be non-NULL
 * - tc must own no allocations (fresh storage or exact empty state)
 * - tc and cfg object storage must not overlap
 * - cfg->data_path must be non-NULL
 * - cfg->ctx, cfg->d_embed, cfg->h_dim must all be > 0
 * - cfg->optimizer must be SGD or Adam
 * - the selected optimizer's values must remain valid in float precision
 * - on failure, tc is left in the valid empty state, except an object-overlap
 *   rejection occurs before either tc or cfg is modified
 *
 * cfg->seed must be in 1..UINT32_MAX; wider values are rejected before I/O.
 * train_rng receives the seed directly; eval_rng receives that value XORed
 * with a fixed stream tag.
 * Full-state resume replaces these initial seeds with the saved RNG state.
 * Checkpoint open/close errors other than ENOENT fail setup; unreadable
 * checkpoints must never trigger fresh initialization.
 */
ml_status ml_train_setup(ml_train_context* tc, const ml_cli_config* cfg);

/*
 * Release all owned memory and restore the empty state.
 * Safe to call multiple times.
 */
void ml_train_context_free(ml_train_context* tc);

/*
 * Sample one batch from the held-out validation split (top_dataset's
 * val_n range, not train_n) and compute its loss: forward + softmax +
 * cross-entropy, no backward pass and no gradient update -- evaluation
 * only.
 *
 * Rules:
 * - tc and cfg must both be non-NULL; tc->model must be valid
 * - cfg->batch must be > 0; cfg->ctx must equal tc->model.ctx
 * - out_val_loss must be non-NULL
 * - output and cfg storage must be disjoint from the context and all owned
 *   buffers, and from one another; rejection occurs before sampling
 * - fails if the dataset's validation split is empty (propagated from
 *   top_dataset_sample_batch, not specially handled here)
 */
ml_status ml_train_eval_loss(ml_train_context* tc, const ml_cli_config* cfg, f32* out_val_loss);

/*
 * Compute loss from the manifest-defined test partition without applying an
 * update. The context must have a nonempty TEST split (raw-file datasets do
 * not). Arguments and aliasing rules are identical to ml_train_eval_loss.
 */
ml_status ml_train_test_loss(ml_train_context* tc, const ml_cli_config* cfg,
                             f32* out_test_loss);

/*
 * Run the core training loop for cfg->steps iterations: sample a batch
 * from the training split, forward, backward, apply the parameter update.
 * The update is SGD (ml_model_apply_gradients, using cfg->lr) or Adam
 * (ml_model_apply_gradients_adam, using tc->adam and cfg->lr/beta1/beta2/
 * eps) depending on cfg->optimizer; when SGD is selected, behavior is
 * byte-for-byte identical to before the optimizer choice existed.
 *
 * Rules:
 * - tc and cfg must both be non-NULL
 * - tc->model must already be valid (i.e. tc came from a successful
 *   ml_train_setup call)
 * - cfg->steps and cfg->batch must both be > 0
 * - cfg->optimizer must be SGD or Adam
 * - selected optimizer values are validated in float precision before work
 * - out_loss and cfg must be disjoint from each other, tc, and all tc-owned
 *   buffers; rejection occurs before RNG, optimizer, or parameter mutation
 * - cfg->ctx must equal tc->model.ctx (tc must have been set up from this
 *   same cfg, or an equivalent one) -- this is checked explicitly because
 *   ml_model_forward has no way to detect a mismatched context length on
 *   its own (see its own doc comment)
 *
 * out_loss must be non-NULL; receives the last training step's batch
 * loss (not a validation-set loss).
 *
 * Every cfg->eval_every global completed steps (at multiples of the cadence), prints the step number, that step's training loss,
 * and a freshly sampled validation loss via ml_train_eval_loss. If
 * eval_loss fails (e.g. empty validation split), the training step
 * itself still completes -- eval reporting is diagnostic, not fatal to
 * training. Each evaluation failure emits a warning with its step and status.
 *
 * Scheduled checkpoint failures warn on stderr and increment
 * checkpoint_save_failures without aborting the loop. Successful writes
 * increment checkpoint_saves. Both counters reset after argument validation
 * on each run. ML_STATUS_OK describes training success; the runner exits
 * nonzero if any scheduled save failed and prints persistence separately.
 */
ml_status ml_train_run(ml_train_context* tc, const ml_cli_config* cfg, f32* out_loss);

#endif
