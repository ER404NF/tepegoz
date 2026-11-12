#ifndef ML_TRANSFORMER_H
#define ML_TRANSFORMER_H

#include <stddef.h>
#include <stdint.h>

#include "ml_status.h"
#include "top_tensor.h"

/*
 * Decoder-only Transformer lifecycle and execution (TR3/TR10): parameter,
 * workspace, forward/backward, optimizer, and multi-head layout contracts.
 *
 * Architecture (docs/ARCHITECTURE.md, "Transformer architecture rewrite"):
 * decoder-only, pre-norm, configurable attention heads with
 * d_head == d_model/n_heads, byte vocabulary of 256, learned absolute
 * positions up to max_seq_len, two-layer
 * ReLU feedforward with biases on both projections, no dropout, untied output
 * matrix with a bias. Q/K/V/attention-output projections are BIAS-FREE.
 *
 * Notation: d = d_model, F = d_ff, N = n_layers, S = max_seq_len.
 * Matrices are row-major and stored (in x out), so that y = x * W.
 *
 * Parameter groups and shapes:
 *   token_embedding   256 x d
 *   pos_embedding     S x d
 *   per block, N times:
 *     ln1_gamma, ln1_beta     d each
 *     w_q, w_k, w_v, w_o      d x d each, no bias
 *     ln2_gamma, ln2_beta     d each
 *     w_1 (d x F), b_1 (F), w_2 (F x d), b_2 (d)
 *   ln_f_gamma, ln_f_beta     d each
 *   w_out (d x 256), b_out (256)
 *
 * Exact parameter count:
 *   P = (514 + S)*d + 256 + N*(4*d*d + 5*d + F*(2*d + 1))
 *
 * Ownership: an ml_transformer OWNS every buffer it points to (the blocks array
 * and every matrix and vector inside it). Each buffer is a separate allocation
 * (7 + 12*N in total). Nothing else may free them, and copying the struct by
 * value creates a non-owning alias that must not be freed.
 */

/* Byte vocabulary: every token is one raw byte (same value as ML_MODEL_VOCAB_SIZE). */
#define ML_TRANSFORMER_VOCAB_SIZE 256

/* LayerNorm epsilon fixed by the architecture contract; used from TR4 on. */
#define ML_TRANSFORMER_LAYERNORM_EPSILON 1e-5f

typedef struct {
    int d_model;
    int d_ff;
    int n_layers;
    int max_seq_len;
    int n_heads;
} ml_transformer_config;

/*
 * Validate a complete transformer configuration and return
 * d_head = d_model / n_heads. All five dimensions must be positive and
 * d_model must be exactly divisible by n_heads. The output is unchanged on
 * failure. Parameter storage remains packed in d_model x d_model Q/K/V/O
 * matrices; each head owns one disjoint d_head-wide output-column slice.
 */
ml_status ml_transformer_config_head_dim(const ml_transformer_config* config,
                                         int* out_head_dim);

/*
 * Reorder packed projected states between row-major model layout and contiguous
 * head-major layout:
 *   packed:     (batch_size * sequence_length) x d_model
 *   head-major: (batch_size * n_heads * sequence_length) x d_head
 * where d_head = d_model / n_heads and head-major row index is
 * ((batch * n_heads + head) * sequence_length + position).
 *
 * All dimensions must be positive, d_model must be divisible by n_heads, and
 * both row products must fit int. Source and destination must be disjoint.
 * Calls allocate nothing and leave the destination unchanged on failure.
 */
ml_status ml_transformer_split_heads(mat_t head_major,
                                     mat_t packed,
                                     int batch_size,
                                     int sequence_length,
                                     int n_heads);
ml_status ml_transformer_merge_heads(mat_t packed,
                                     mat_t head_major,
                                     int batch_size,
                                     int sequence_length,
                                     int n_heads);

/*
 * Optional allocation hooks (used for fault injection in tests). All-NULL means
 * calloc/free. Both functions must be set or both NULL. calloc_fn must return
 * zero-initialized memory (or NULL on failure); free_fn releases it. The
 * allocator is copied into the model and used for every allocation and release
 * of that model, so the model remains self-consistent. ctx is borrowed and must
 * outlive the model.
 */
typedef struct {
    void* (*calloc_fn)(void* ctx, size_t count, size_t size);
    void (*free_fn)(void* ctx, void* ptr);
    void* ctx;
} ml_transformer_allocator;

typedef struct {
    f32* ln1_gamma;
    f32* ln1_beta;
    mat_t w_q;
    mat_t w_k;
    mat_t w_v;
    mat_t w_o;
    f32* ln2_gamma;
    f32* ln2_beta;
    mat_t w_1;
    f32* b_1;
    mat_t w_2;
    f32* b_2;
} ml_transformer_block;

/*
 * Valid empty state (before init / after free): config all zero, param_count 0,
 * blocks NULL, every mat_t {NULL, 0, 0}, every vector pointer NULL, allocator
 * all-NULL.
 */
typedef struct {
    ml_transformer_config config;
    size_t param_count;
    ml_transformer_allocator allocator;

    mat_t token_embedding;
    mat_t pos_embedding;
    ml_transformer_block* blocks;
    f32* ln_f_gamma;
    f32* ln_f_beta;
    mat_t w_out;
    f32* b_out;
} ml_transformer;

/*
 * Cached activations for one transformer block. Every mat_t is a non-owning
 * view into ml_transformer_workspace.storage; callers must never free an
 * individual view. Hidden rows use batch-major row b*sequence+position.
 * q/k/v and attention_output are head-major
 * `(batch*n_heads*sequence) x d_head`. attention_probs has
 * `(batch*n_heads*sequence)` rows and `sequence` columns; each batch/head pair
 * occupies an independent causal sequence x sequence square.
 */
typedef struct {
    mat_t input;
    mat_t ln1;
    mat_t q;
    mat_t k;
    mat_t v;
    mat_t attention_probs;
    mat_t attention_output;
    mat_t projected_attention;
    mat_t residual1;
    mat_t ln2;
    mat_t ff1_pre;
    mat_t ff1;
    mat_t ff2;
    mat_t output;
} ml_transformer_layer_workspace;

/*
 * Reusable forward/backward workspace for one fixed model shape, batch size,
 * and sequence length. Owned allocations are exactly `layers` and `storage`.
 * All mat_t fields, including fields inside layers, are non-owning views into
 * storage. Compute functions allocate nothing after a workspace is supplied.
 */
typedef struct {
    ml_transformer_config config;
    int batch_size;
    int sequence_length;
    size_t element_count;
    ml_transformer_allocator allocator;
    ml_transformer_layer_workspace* layers;
    f32* storage;

    mat_t final_norm;
    mat_t logits;
    mat_t scratch_hidden_a;
    mat_t scratch_hidden_b;
    mat_t scratch_hidden_c;
    mat_t scratch_q;
    mat_t scratch_k;
    mat_t scratch_v;
    mat_t scratch_ff_a;
    mat_t scratch_ff_b;
    mat_t scratch_attention_a;
    mat_t scratch_attention_b;
} ml_transformer_workspace;

/*
 * Reset every workspace field to the exact empty state without allocating or
 * freeing. NULL is a no-op. It is safe only for fresh or already-freed storage.
 */
void ml_transformer_workspace_set_empty(ml_transformer_workspace* workspace);

/*
 * Query the number of f32 arena elements and bytes required for all forward
 * activations and backward scratch. config/out must be non-NULL; dimensions,
 * batch_size, and sequence_length must be positive; sequence_length must not
 * exceed max_seq_len. Every product/sum is checked before execution. The output
 * is unchanged on failure.
 */
ml_status ml_transformer_workspace_element_count(const ml_transformer_config* config,
                                                 int batch_size,
                                                 int sequence_length,
                                                 size_t* out_count);
ml_status ml_transformer_workspace_byte_size(const ml_transformer_config* config,
                                             int batch_size,
                                             int sequence_length,
                                             size_t* out_bytes);

/*
 * Allocate the layer metadata and one zeroed f32 arena, then bind every view.
 * workspace must be fresh or already freed. Any validation/allocation failure
 * restores the exact empty state. No model parameter is borrowed or owned.
 */
ml_status ml_transformer_workspace_init(ml_transformer_workspace* workspace,
                                        const ml_transformer_config* config,
                                        int batch_size,
                                        int sequence_length);

/* Explicit allocation hooks for deterministic failure-at-each-index tests. */
ml_status ml_transformer_workspace_init_with_allocator(
    ml_transformer_workspace* workspace,
    const ml_transformer_config* config,
    int batch_size,
    int sequence_length,
    const ml_transformer_allocator* allocator);

/* Return 1 only for an exact, finite, non-overlapping workspace layout. */
int ml_transformer_workspace_is_valid(const ml_transformer_workspace* workspace);

/* Zero the complete arena for safe reuse without changing shapes or ownership. */
ml_status ml_transformer_workspace_reset(ml_transformer_workspace* workspace);

/* Release both owned allocations and restore exact empty state; NULL is a no-op. */
void ml_transformer_workspace_free(ml_transformer_workspace* workspace);

/*
 * Run one complete pre-normalization transformer block. input/output are
 * `(batch*sequence) x d_model`; layer_index selects the workspace cache.
 * The call performs no allocation. On success output and the selected layer's
 * activation cache contain the result; input and parameters are unchanged.
 * Output may be exactly workspace->layers[layer_index].output or a disjoint
 * caller buffer. Invalid shape, overlap, model/workspace, or non-finite state
 * is rejected before caller output is modified.
 */
ml_status ml_transformer_block_forward(const ml_transformer* model,
                                       int layer_index,
                                       mat_t input,
                                       mat_t output,
                                       ml_transformer_workspace* workspace);

/*
 * Complete decoder forward pass. tokens is batch-major with exactly
 * batch_size*sequence_length bytes. logits is `(batch*sequence) x 256`.
 * sequence_length must be within the model's configured maximum and workspace
 * shape must match. The call resets/reuses workspace and allocates nothing.
 */
ml_status ml_transformer_forward(const ml_transformer* model,
                                 const uint8_t* tokens,
                                 size_t token_count,
                                 int batch_size,
                                 int sequence_length,
                                 mat_t logits,
                                 ml_transformer_workspace* workspace);

/* Gradient storage mirrors every transformer parameter and owns its buffers. */
typedef struct {
    ml_transformer values;
} ml_transformer_gradients;

void ml_transformer_gradients_set_empty(ml_transformer_gradients* gradients);
ml_status ml_transformer_gradients_init(ml_transformer_gradients* gradients,
                                        const ml_transformer_config* config);
int ml_transformer_gradients_is_valid(const ml_transformer_gradients* gradients,
                                      const ml_transformer* model);
ml_status ml_transformer_gradients_zero(ml_transformer_gradients* gradients);
void ml_transformer_gradients_free(ml_transformer_gradients* gradients);

/*
 * Complete reverse pass for the most recent successful forward call using the
 * same tokens/workspace. dlogits is `(batch*sequence) x 256`. Every parameter
 * gradient is overwritten with a fresh gradient; repeated token indices are
 * scatter-added. The call allocates nothing.
 */
ml_status ml_transformer_backward(const ml_transformer* model,
                                  const uint8_t* tokens,
                                  size_t token_count,
                                  mat_t dlogits,
                                  ml_transformer_workspace* workspace,
                                  ml_transformer_gradients* gradients);

typedef struct {
    ml_transformer_gradients first_moment;
    ml_transformer_gradients second_moment;
    uint64_t step;
} ml_transformer_adam_state;

void ml_transformer_adam_set_empty(ml_transformer_adam_state* state);
ml_status ml_transformer_adam_init(ml_transformer_adam_state* state,
                                   const ml_transformer_config* config);
int ml_transformer_adam_is_valid(const ml_transformer_adam_state* state,
                                 const ml_transformer* model);
void ml_transformer_adam_free(ml_transformer_adam_state* state);

/* Transactional finite-checked optimizer updates over every parameter. */
ml_status ml_transformer_apply_sgd(ml_transformer* model,
                                   const ml_transformer_gradients* gradients,
                                   f32 learning_rate);
ml_status ml_transformer_apply_adam(ml_transformer* model,
                                    const ml_transformer_gradients* gradients,
                                    ml_transformer_adam_state* state,
                                    f32 learning_rate,
                                    f32 beta1,
                                    f32 beta2,
                                    f32 epsilon);

/*
 * Reset the struct to the valid empty state WITHOUT freeing anything. Only safe
 * on a struct that owns no allocations (fresh storage, or after
 * ml_transformer_free); calling it on an owning struct leaks. NULL is a no-op.
 */
void ml_transformer_set_empty(ml_transformer* model);

/*
 * Total parameter count P = (514 + S)*d + 256 + N*(4*d*d + 5*d + F*(2*d + 1))
 * for a configuration, computed group by group.
 *
 * Rules:
 * - config and out_count must be non-NULL
 * - all five dimensions must be > 0 and d_model must be divisible by n_heads
 * - every multiplication and addition is checked BEFORE it is performed, so a
 *   configuration whose count does not fit size_t is rejected, never wrapped
 * - *out_count is written only on success; on any failure it is left unchanged
 *
 * Returns ML_STATUS_OK, or ML_STATUS_INVALID_ARGUMENT for a NULL argument, a
 * non-positive dimension or an overflowing configuration.
 */
ml_status ml_transformer_config_param_count(const ml_transformer_config* config,
                                            size_t* out_count);

/*
 * Parameter storage in bytes: count * sizeof(f32), with the same rules as
 * ml_transformer_config_param_count plus a check that the byte size itself fits
 * size_t (a count can fit while its byte size does not). *out_bytes is written
 * only on success.
 */
ml_status ml_transformer_config_param_bytes(const ml_transformer_config* config,
                                            size_t* out_bytes);

/*
 * The same two queries for an existing model, computed from model->config (not
 * from the stored param_count, so they also expose a count that disagrees with
 * the config; ml_transformer_is_valid rejects such a model). An empty model has
 * no valid configuration and is rejected with ML_STATUS_INVALID_ARGUMENT.
 */
ml_status ml_transformer_param_count(const ml_transformer* model, size_t* out_count);
ml_status ml_transformer_param_bytes(const ml_transformer* model, size_t* out_bytes);

/*
 * Allocate and initialize every parameter for a configuration.
 *
 * Rules:
 * - model must be non-NULL
 * - model must own no allocations on entry (fresh storage or the valid empty
 *   state); like ml_model_init it is first placed in the empty state, so an
 *   owning model passed here would leak. Use ml_transformer_free first.
 * - config must be non-NULL with all four dimensions > 0, and the parameter
 *   count and byte size must not overflow size_t (see
 *   ml_transformer_config_param_bytes). These size checks run BEFORE any
 *   allocation. config may point into *model: it is copied before the reset.
 * - seed seeds a generator owned by this call (ml_rng_seed; seed 0 is remapped
 *   to a fixed nonzero constant by the RNG, so seeds 0 and that constant give
 *   identical parameters)
 *
 * Initialization scales, per parameter class (uniform draws are on [-b, b)):
 *   token_embedding, pos_embedding                 b = 0.02
 *   w_q, w_k, w_v, w_o, w_1, w_2, w_out           b = sqrt(6 / (fan_in + fan_out))
 *     (Xavier uniform; fan_in/fan_out are the matrix rows/columns: d x d for
 *     the attention matrices, d x F for w_1, F x d for w_2, d x 256 for w_out;
 *     b is computed in double and narrowed to f32)
 *   ln1/ln2/ln_f gamma                             1.0
 *   ln1/ln2/ln_f beta                              0.0
 *   b_1, b_2, b_out                                0.0
 *
 * Determinism: the same config and seed give bit-identical parameters on the
 * same build. Draws are consumed in a fixed order: token_embedding,
 * pos_embedding, then for each block 0..N-1 w_q, w_k, w_v, w_o, w_1, w_2, and
 * finally w_out. gamma, beta and biases consume no draws.
 *
 * Failure state: on every failure with a non-NULL model, everything already
 * allocated is released and the model is in the valid empty state.
 * ML_STATUS_INVALID_ARGUMENT: NULL model/config, bad dimension, overflow, bad
 * allocator. ML_STATUS_ERROR: allocation or random-generation failure.
 *
 * Returns ML_STATUS_OK on success; the model then owns 7 + 12*N buffers.
 */
ml_status ml_transformer_init(ml_transformer* model,
                              const ml_transformer_config* config,
                              uint32_t seed);

/*
 * Same as ml_transformer_init with explicit allocation hooks (fault injection).
 * allocator == NULL, or one with both functions NULL, means calloc/free. A
 * hook set with exactly one function is rejected with
 * ML_STATUS_INVALID_ARGUMENT. The allocator is copied into the model.
 */
ml_status ml_transformer_init_with_allocator(ml_transformer* model,
                                             const ml_transformer_config* config,
                                             uint32_t seed,
                                             const ml_transformer_allocator* allocator);

/*
 * Returns 1 only if the model is a complete, internally consistent, finite
 * transformer, otherwise 0. Never modifies the model. Checks, in this order
 * (the count check precedes any access to blocks, so a corrupted n_layers
 * cannot cause an out-of-bounds read):
 *   1. model non-NULL; all four config dimensions > 0
 *   2. the parameter count computed from the config succeeds (no overflow) and
 *      equals the stored param_count
 *   3. the allocator hooks are both set or both NULL
 *   4. blocks and every buffer pointer are non-NULL, and every matrix has
 *      exactly its documented shape
 *   5. the element counts of all buffers add up to param_count
 *   6. all buffers, the blocks array and the model object are pairwise
 *      disjoint
 *   7. every value in every buffer is finite (no NaN or Inf)
 * Steps 5-7 are evaluated in one pass over the buffers (per buffer: overlap,
 * then finiteness; the element-count total is compared last); only the result
 * is specified, not the order within that pass.
 * An empty model is not valid (it has no parameters).
 *
 * Limit: the blocks array carries no stored length, so config.n_layers (verified
 * against param_count) is trusted to be its length. A forgery that changes
 * n_layers AND param_count consistently cannot be detected here.
 */
int ml_transformer_is_valid(const ml_transformer* model);

/*
 * Release every owned buffer with the model's allocator and restore the empty
 * state. NULL is a no-op and the call is idempotent, so a second call (or a call
 * on an empty model) does nothing. The model's config.n_layers and blocks
 * pointer are trusted to describe what is owned; a forged owning model must be
 * rejected by ml_transformer_is_valid before it is freed.
 */
void ml_transformer_free(ml_transformer* model);

#endif
