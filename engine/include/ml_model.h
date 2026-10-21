#ifndef ML_MODEL_H
#define ML_MODEL_H

#include <stdint.h>

#include "ml_rng.h"
#include "ml_status.h"
#include "top_tensor.h"

/*
 * Byte-level vocabulary size: every token is exactly one raw byte.
 */
#define ML_MODEL_VOCAB_SIZE 256

/*
 * A single-hidden-layer MLP over concatenated context-byte embeddings:
 *
 *   embedding lookup (ctx bytes) -> concat -> W1/b1 -> ReLU -> W2/b2 -> logits
 *
 * Shapes:
 * - embedding: (ML_MODEL_VOCAB_SIZE x d_embed)
 * - w1: ((ctx * d_embed) x h_dim), b1: length h_dim
 * - w2: (h_dim x ML_MODEL_VOCAB_SIZE), b2: length ML_MODEL_VOCAB_SIZE
 *
 * Valid empty state (before init / after free):
 *   ctx == 0, d_embed == 0, h_dim == 0, every mat_t empty, both bias
 *   pointers NULL.
 */
typedef struct {
    int ctx;
    int d_embed;
    int h_dim;

    mat_t embedding;
    mat_t w1;
    f32* b1;
    mat_t w2;
    f32* b2;
} ml_model;

/*
 * Reset model to the deterministic empty state without freeing anything.
 * Only safe to call on a model that owns no allocations (e.g. before the
 * first init, or after ml_model_free).
 */
void ml_model_set_empty(ml_model* model);

/*
 * Allocate and randomly initialize all parameters.
 *
 * Rules:
 * - model must be non-NULL
 * - model must own no allocations (fresh storage or valid empty state); use
 *   ml_model_free before reinitializing an already-owned model
 * - ctx, d_embed, h_dim must all be > 0
 * - ctx*d_embed must fit in int
 * - rng must be non-NULL and already seeded
 * - model and rng object storage must not overlap
 * - weights are drawn uniformly from [-scale, scale] with
 *   scale = 1 / sqrt(fan_in) per layer; biases start at zero
 * - on failure after a non-NULL model is supplied, model is left in the valid
 *   empty state (any partial allocation is released), except an object-overlap
 *   rejection occurs before either model or rng storage is modified
 *
 * Returns ML_STATUS_OK on success.
 */
ml_status ml_model_init(ml_model* model, int ctx, int d_embed, int h_dim, ml_rng* rng);

/*
 * Release all owned memory and restore the empty state.
 * Safe to call multiple times.
 */
void ml_model_free(ml_model* model);

/*
 * Returns 1 if every field is internally consistent (correct shapes given
 * ctx/d_embed/h_dim, non-NULL owned buffers) and all five owned parameter
 * byte ranges are pairwise disjoint, otherwise 0.
 */
int ml_model_is_valid(const ml_model* model);

/*
 * Intermediate buffers for one forward pass over a batch, reused by the
 * (future) backward pass.
 *
 * embed_out: (batch*ctx x d_embed), owns memory. Raw embedding-lookup
 *   output, one row per context position.
 * x_concat: (batch x ctx*d_embed), does NOT own memory -- it is a
 *   reinterpretation of embed_out's same buffer (row-major
 *   (batch*ctx, d_embed) and (batch, ctx*d_embed) are the same flat
 *   layout), so freeing embed_out invalidates it too.
 * h: (batch x h_dim), owns memory. Post-ReLU hidden activation.
 * logits: (batch x ML_MODEL_VOCAB_SIZE), owns memory. Pre-softmax output.
 */
typedef struct {
    mat_t embed_out;
    mat_t x_concat;
    mat_t h;
    mat_t logits;
    int batch;
} ml_model_activations;

void ml_model_activations_set_empty(ml_model_activations* act);

/*
 * Allocate activation buffers sized for one batch against the given model.
 *
 * Rules:
 * - act and model must be non-NULL
 * - act must own no allocations (fresh storage or valid empty state)
 * - model must be valid (ml_model_is_valid)
 * - act and model object storage must not overlap
 * - batch must be > 0
 * - batch*model->ctx must fit in int
 * - on failure after a non-NULL act is supplied, act is left in the valid
 *   empty state, except an object-overlap rejection occurs before either
 *   object is modified
 */
ml_status ml_model_activations_alloc(ml_model_activations* act, const ml_model* model, int batch);

/*
 * Release all owned memory and restore the empty state.
 * Safe to call multiple times.
 */
void ml_model_activations_free(ml_model_activations* act);

/*
 * Run the forward pass for one batch of context bytes:
 *   embedding lookup -> concat -> W1/b1 -> ReLU -> W2/b2 -> logits
 *
 * Rules:
 * - model must be valid
 * - context_bytes must be non-NULL and contain exactly
 *   act->batch * model->ctx bytes, row-major (batch, ctx)
 * - act must already be allocated via ml_model_activations_alloc against
 *   the same model and the same batch size
 * - act->x_concat must remain the exact shape-only view of act->embed_out
 *   created by ml_model_activations_alloc; rebinding either view is invalid
 * - every entry of context_bytes must be < ML_MODEL_VOCAB_SIZE (always
 *   true for uint8_t, kept as an explicit precondition for clarity)
 * - model, context, and activation-owned byte ranges must be pairwise
 *   disjoint, except for x_concat's required exact view of embed_out
 *
 * On success, act->logits holds the batch's pre-softmax logits and
 * act->embed_out / act->h are populated for later reuse by backward.
 * Any failure leaves every activation buffer unchanged.
 */
ml_status ml_model_forward(const ml_model* model,
                           const uint8_t* context_bytes,
                           ml_model_activations* act);

/*
 * Gradients w.r.t. every model parameter, same shapes as ml_model's own
 * embedding/w1/b1/w2/b2.
 */
typedef struct {
    mat_t d_embedding;
    mat_t d_w1;
    f32* d_b1;
    mat_t d_w2;
    f32* d_b2;
} ml_model_gradients;

void ml_model_gradients_set_empty(ml_model_gradients* grad);

/*
 * Allocate gradient buffers matching the given model's shapes, zeroed.
 * grad must own no allocations on entry (fresh storage or an object already
 * placed in the empty state). model must be valid, and grad/model object
 * storage must not overlap. Every failure with a non-NULL grad leaves grad in
 * the exact empty state, except an object-overlap rejection occurs before
 * either object is modified.
 */
ml_status ml_model_gradients_alloc(ml_model_gradients* grad, const ml_model* model);

/*
 * Reset every gradient buffer to zero without freeing it. Call this before
 * ml_model_backward if accumulating a fresh (non-accumulated) gradient.
 */
void ml_model_gradients_zero(ml_model_gradients* grad);

/*
 * Release all owned memory and restore the empty state.
 * Safe to call multiple times.
 */
void ml_model_gradients_free(ml_model_gradients* grad);

/*
 * Returns 1 if grad's shapes are consistent with model and all model and
 * gradient byte ranges are pairwise disjoint, otherwise 0.
 */
int ml_model_gradients_is_valid(const ml_model_gradients* grad, const ml_model* model);

/*
 * Backward pass through the same batch act was just populated for by
 * ml_model_forward.
 *
 * Rules:
 * - model must be valid; act must have come from ml_model_forward against
 *   this same model (same shapes)
 * - act->x_concat must still reference act->embed_out's exact storage
 * - context_bytes: same array passed to ml_model_forward for this act
 * - targets: act->batch byte class targets, one per batch row
 * - grad must already be allocated via ml_model_gradients_alloc against
 *   this model
 * - out_loss must be non-NULL; receives the batch's mean cross-entropy loss
 * - model, activation, gradient, and out_loss byte ranges must be pairwise
 *   disjoint, except for x_concat's required exact view of embed_out
 *
 * This function always computes a FRESH gradient into grad -- every field
 * is overwritten, not accumulated, regardless of grad's prior contents.
 * (d_w1/d_w2/d_b1/d_b2 are naturally overwritten by the primitives they're
 * computed with; d_embedding is explicitly zeroed first since its own
 * primitive, mat_embedding_backward, only knows how to scatter-add.)
 * ml_model_gradients_zero is a separate utility for callers who want to
 * explicitly reset a gradient buffer outside of a backward call; it is not
 * required before calling this function.
 *
 * On success, act->logits is overwritten with softmax probabilities (it is no
 * longer usable as raw logits), grad is replaced with the fresh gradient, and
 * out_loss is written. Any failure leaves all three caller-owned destinations
 * unchanged.
 */
ml_status ml_model_backward(const ml_model* model,
                            ml_model_activations* act,
                            const uint8_t* context_bytes,
                            const uint8_t* targets,
                            ml_model_gradients* grad,
                            f32* out_loss);

/*
 * Apply one plain SGD step to every parameter:
 *   param -= lr * grad
 *
 * Rules:
 * - model must be valid
 * - grad must be valid against model (ml_model_gradients_is_valid)
 * - model and gradient buffers must be pairwise disjoint
 * - lr must be finite and > 0
 * - model parameters and gradients must all be finite; numeric-state failure
 *   or any proposed update outside finite f32 range is rejected before any
 *   parameter is modified
 */
ml_status ml_model_apply_gradients(ml_model* model, const ml_model_gradients* grad, f32 lr);

/*
 * Adam optimizer state: first-moment (m) and second-moment (v)
 * moving-average buffers, same shapes as ml_model's own
 * embedding/w1/b1/w2/b2 (mirroring ml_model_gradients's shape exactly),
 * plus a step counter used for bias correction.
 */
typedef struct {
    mat_t m_embedding;
    mat_t v_embedding;
    mat_t m_w1;
    mat_t v_w1;
    f32* m_b1;
    f32* v_b1;
    mat_t m_w2;
    mat_t v_w2;
    f32* m_b2;
    f32* v_b2;
    long step;
} ml_adam_state;

void ml_adam_state_set_empty(ml_adam_state* adam);

/*
 * Allocate m/v buffers matching the given model's shapes, all zeroed, and
 * reset the step counter to 0. adam must own no allocations on entry (fresh
 * storage or an object already placed in the empty state). model must be
 * valid, and adam/model object storage must not overlap. Every failure with a
 * non-NULL adam leaves adam in the exact empty state, except an object-overlap
 * rejection occurs before either object is modified.
 */
ml_status ml_adam_state_alloc(ml_adam_state* adam, const ml_model* model);

/*
 * Release all owned memory and restore the empty state (including
 * resetting the step counter to 0).
 * Safe to call multiple times.
 */
void ml_adam_state_free(ml_adam_state* adam);

/*
 * Returns 1 if adam's buffer shapes are consistent with model and all model
 * and Adam-moment byte ranges are pairwise disjoint, otherwise 0.
 * This structural check does not constrain the step counter; the update API
 * separately requires a non-negative step smaller than LONG_MAX.
 */
int ml_adam_state_is_valid(const ml_adam_state* adam, const ml_model* model);

/*
 * Apply one Adam optimizer step to every parameter, using and updating
 * adam's moving averages and step counter:
 *   m = beta1*m + (1-beta1)*grad
 *   v = beta2*v + (1-beta2)*grad^2
 *   step += 1
 *   m_hat = m / (1 - beta1^step)
 *   v_hat = v / (1 - beta2^step)
 *   param -= lr * m_hat / (sqrt(v_hat) + eps)
 *
 * Rules:
 * - model must be valid
 * - grad must be valid against model (ml_model_gradients_is_valid)
 * - adam must be valid against model (ml_adam_state_is_valid)
 * - model, gradient, and Adam buffers must be pairwise disjoint
 * - lr, beta1, beta2, and eps must be finite; lr and eps must be > 0;
 *   beta1 and beta2 must each be in (0, 1)
 * - adam->step must be non-negative and smaller than LONG_MAX
 * - model parameters, gradients, and every Adam moment must be finite; invalid
 *   numeric state, bias correction, prospective moment, or parameter update is
 *   rejected before step/state/parameter mutation
 */
ml_status ml_model_apply_gradients_adam(ml_model* model,
                                        const ml_model_gradients* grad,
                                        ml_adam_state* adam,
                                        f32 lr,
                                        f32 beta1,
                                        f32 beta2,
                                        f32 eps);

/*
 * Checkpoint file format (little design decision made once, not per
 * milestone): a fixed-size header (magic, format version, ctx, d_embed,
 * h_dim as raw int32/uint32, platform-native byte order -- no
 * cross-platform portability requirement exists for this project, same
 * assumption top_dataset already makes for its own byte I/O) followed by
 * the five parameter buffers as raw f32, in this fixed order:
 *   embedding, w1, b1, w2, b2
 * V2 appends extension length/data and CRC-32 (see below).
 * Load re-derives every buffer's length from the header's ctx/d_embed/
 * h_dim and checks the exact expected file size before allocation. Rejects non-finite values
 * (NaN/Inf), truncation, and trailing bytes as corrupt-file signals.
 */
#define ML_CKPT_MAGIC 0x54455A31u /* "TEZ1", arbitrary distinguishing constant */
#define ML_CKPT_VERSION 2u
/* Maximum complete checkpoint size; enforced before allocating file buffers. */
#define ML_CKPT_MAX_BYTES (256ULL * 1024ULL * 1024ULL)

/* Internal persistence interface for training: v2 stores model parameters,
 * a uint64 extension length, extension bytes, then a CRC-32 over all preceding
 * bytes. Successful load returns malloc-owned extension storage (free it).
 * Output objects must be disjoint and extension outputs fresh on entry.
 * Legacy v1 model files remain readable but have no integrity checksum.
 * Save flushes OS file buffers before replacement; POSIX also syncs the parent
 * directory. A directory-sync failure can be reported after replacement. */
ml_status ml_model_save_checkpoint_extended(const ml_model* model, const char* path,
                                            const void* extension, size_t extension_bytes);
ml_status ml_model_load_checkpoint_extended(ml_model* model, const char* path,
                                            void** extension, size_t* extension_bytes);
uint32_t ml_checkpoint_crc32(uint32_t crc, const void* data, size_t bytes);

/*
 * Write model's parameters to path in the format described above. The complete
 * file is written to an exclusively created same-directory staging file,
 * flushed through OS file buffers and closed first; only then is it atomically replaced into path.
 * Concurrent writers use separate staging files; last successful replacement
 * wins. Existing staging files are skipped (up to 128 candidate names).
 * Windows sharing/access conflicts during replacement receive bounded retries.
 * A write/flush/close/replace failure removes only this call's temporary file and preserves
 * an existing destination whenever the platform replacement primitive does.
 * Rules: model must be structurally valid with all finite parameters, and path
 * must be non-NULL. Non-finite model state is rejected before a temporary file
 * is created or an existing destination is touched.
 */
ml_status ml_model_save_checkpoint(const ml_model* model, const char* path);

/*
 * Transactionally load parameters from path into model, allocating fresh
 * buffers sized from the file's own header. Before the call, model must be in
 * the valid empty state (via ml_model_set_empty) or be a valid owned model.
 * A valid owned model is freed and replaced only after the entire checkpoint
 * has been read and validated; malformed files never leak or discard it.
 *
 * Rejects: missing/unreadable file, wrong magic/version, non-positive
 * dimensions in the header, a truncated file (short read on any buffer),
 * or non-finite values in any loaded buffer.
 *
 * On failure, model is unchanged. A destination that is neither valid-empty
 * nor a valid owned model is rejected with ML_STATUS_INVALID_STATE.
 */
ml_status ml_model_load_checkpoint(ml_model* model, const char* path);

#endif
