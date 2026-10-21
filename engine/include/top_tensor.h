#ifndef TOP_TENSOR_H
#define TOP_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#include "ml_rng.h"
#include "ml_status.h"

/*
 * f32 is the model-facing float type.
 * We use float here because the neural-network path should not depend
 * on the older double-based top_matrix utility layer.
 */
typedef float f32;

/*
 * Small 2D matrix view/owner.
 *
 * data:
 * - Heap-owned by mat_alloc.
 * - Row-major layout.
 *
 * rows / cols:
 * - Positive dimensions when valid.
 */
typedef struct {
    f32* data;
    int rows;
    int cols;
} mat_t;

typedef struct {
    double min;
    double max;
    double mean;
} stats_t;

mat_t mat_alloc(int rows, int cols);
void mat_free(mat_t* m);

void mat_zero(mat_t m);
void mat_fill(mat_t m, f32 value);

/* Copy equal-shaped matrices. Overlapping source/destination views are safe. */
ml_status mat_copy(mat_t dst, mat_t src);
/*
 * Add a finite length-y.cols bias vector to every row in place. b must not
 * overlap y. Every proposed result must fit finite f32; all results are
 * preflighted before y is modified.
 */
ml_status mat_add_bias_rowwise(mat_t y, const f32* b);
void mat_relu_inplace(mat_t y);

/*
 * Matrix product y = a*b. y must have shape (a.rows, b.cols) and must not
 * alias either input because the implementation overwrites the complete
 * output. a and b may alias each other. Both inputs must contain only finite
 * values, and every dot product must fit finite f32. The complete product is
 * preflighted before y is modified.
 */
ml_status mat_matmul(mat_t y, mat_t a, mat_t b);

/*
 * Transpose src into dst.
 * dst must be pre-allocated with dst.rows == src.cols and dst.cols == src.rows.
 * dst and src must not alias, including for square matrices.
 */
ml_status mat_transpose(mat_t dst, mat_t src);

/*
 * Numerically-stable softmax applied independently to each row of y, in place.
 * Finite logits and -INFINITY mask entries are accepted; NaN, +INFINITY, or a
 * row containing no finite logit is rejected before any row is modified.
 */
ml_status mat_softmax_rowwise_inplace(mat_t y);

/*
 * Generic backward pass for mat_softmax_rowwise_inplace (the
 * softmax-Jacobian-vector product), for use anywhere softmax feeds into
 * something other than the fused cross-entropy loss already covered by
 * mat_softmax_cross_entropy_backward (e.g. attention weights).
 *
 * y is the post-softmax forward output (a row-wise probability
 * distribution). dy is the gradient flowing back from downstream. dx
 * receives the gradient with respect to the pre-softmax input:
 *   dx[r,c] = y[r,c] * (dy[r,c] - sum_k y[r,k] * dy[r,k])
 *
 * dx, y, and dy must all have the same shape. dx must not alias y or dy.
 * dy must contain only finite values. Every y row must contain finite values
 * in [0,1] and sum to 1 within 1e-4. Every result must fit finite f32. All rows
 * and results are preflighted before dx is modified.
 */
ml_status mat_softmax_rowwise_backward(mat_t dx, mat_t y, mat_t dy);

/*
 * Mean cross-entropy loss of probs (row-wise probability distributions,
 * e.g. the output of mat_softmax_rowwise_inplace) against integer class
 * targets, one per row.
 *
 * target_count must equal probs.rows. Each targets[r] must be < probs.cols.
 * Every probability must be finite and in [0, 1], every row must sum to 1
 * within 1e-4, and the target-class probability in each row must be greater
 * than zero. out_loss is modified
 * only after all inputs have been validated and the loss has been computed.
 * out_loss must not overlap probs or targets.
 */
ml_status mat_cross_entropy_loss_from_probs(mat_t probs,
                                            const uint8_t* targets,
                                            size_t target_count,
                                            f32* out_loss);

/*
 * Gradient of mean cross-entropy loss with respect to pre-softmax logits,
 * given the post-softmax probs and the same integer class targets used by
 * mat_cross_entropy_loss_from_probs:
 *   grad_out[r,c] = (probs[r,c] - onehot(targets[r])[c]) / probs.rows
 *
 * grad_out must be pre-allocated with the same shape as probs and must not
 * overlap probs or targets. Every
 * probability must be finite and in [0, 1], and every row must sum to 1 within
 * 1e-4. The complete probability matrix and target array are validated before
 * grad_out is modified.
 */
ml_status mat_softmax_cross_entropy_backward(mat_t probs,
                                             const uint8_t* targets,
                                             size_t target_count,
                                             mat_t grad_out);

/*
 * Backward pass for mat_relu_inplace.
 *
 * y is the post-ReLU forward output (relu(x)), dy is the gradient flowing
 * back from downstream. dx receives the gradient with respect to the
 * pre-activation input:
 *   dx[i] = (y[i] > 0) ? dy[i] : 0
 *
 * dx, y, and dy must all have the same shape. dx must not alias y or dy.
 */
ml_status mat_relu_backward(mat_t dx, mat_t y, mat_t dy);

/*
 * Backward pass for mat_add_bias_rowwise: the bias gradient is the
 * column-wise sum of dy over the batch (row) dimension.
 *   out_bias_grad[c] = sum_r dy[r,c]
 *
 * out_bias_grad must be a pre-allocated buffer of length dy.cols and must not
 * overlap dy. dy must contain only finite values, and every column sum must
 * fit finite f32. All reductions are preflighted before out_bias_grad is
 * modified.
 */
ml_status mat_bias_grad_rowwise(mat_t dy, f32* out_bias_grad);

/*
 * In-place scaled accumulate (axpy): y += alpha * x.
 * Used both to accumulate gradients and to apply parameter updates
 * (alpha = -learning_rate).
 *
 * y and x must have the same shape and contain only finite values; alpha must
 * be finite. Exact y == x aliasing is supported, but shifted/partial overlap
 * is rejected before y is modified.
 */
ml_status mat_axpy_inplace(mat_t y, f32 alpha, mat_t x);

/*
 * In-place elementwise scale: m *= factor. m and factor must be finite and
 * are validated before m is modified.
 */
ml_status mat_scale_inplace(mat_t m, f32 factor);

/*
 * Top-k filtering, applied per row, in place.
 *
 * For each row, find the k-th largest value (the threshold) and set every
 * entry strictly below it to -INFINITY, leaving entries >= threshold
 * unchanged. Entries tied with the threshold all survive, so more than k
 * entries can remain when there are ties.
 *
 * This is designed to run on raw (pre-softmax) logits, not post-softmax
 * probabilities: mat_softmax_rowwise_inplace already handles -INFINITY
 * inputs correctly (exp(-inf - max) == 0 exactly, contributing nothing to
 * the row's normalizing sum), so masked entries end up with exactly zero
 * probability without needing a separate renormalization step. Masking
 * post-softmax probabilities to zero instead would leave the row's
 * remaining probabilities summing to less than 1.
 *
 * k <= 0 or k >= logits.cols is treated as "no restriction" (a no-op),
 * matching cfg->topk's existing CLI convention where 0 means unrestricted.
 * All input logits must be finite; invalid numeric input and scratch-size
 * overflow are rejected before the matrix is modified.
 */
ml_status mat_topk_mask_inplace(mat_t logits, int k);

/*
 * Sample one class index from a single row of a probability distribution
 * (e.g. the output of mat_softmax_rowwise_inplace, optionally after
 * mat_topk_mask_inplace) using the given RNG.
 *
 * Draws u in [0, 1) and walks the row's cumulative sum until it exceeds
 * u, returning that column index. If float rounding leaves the row's
 * cumulative sum just under 1.0 (so the walk never exceeds u), falls back
 * to the last positive-probability column rather than a zero-mass tail.
 *
 * probs must be valid; row must be in [0, probs.rows); rng and out_index
 * must both be non-NULL. The probability matrix, RNG state, and output index
 * byte ranges must be pairwise disjoint. The complete selected row must contain finite
 * probabilities in [0, 1], at least one positive entry, and sum to 1 within
 * 1e-4. Invalid rows are rejected before RNG state or out_index is modified.
 */
ml_status mat_sample_row_multinomial(mat_t probs, int row, ml_rng* rng, int* out_index);

/*
 * Fill every element of m with an independent uniform random value drawn
 * from [low, high), using the given (already-seeded) deterministic RNG.
 * Intended for weight initialization.
 *
 * Requires finite bounds with low < high. Float conversion is clamped to the
 * nearest representable value below high if rounding would otherwise include
 * the excluded endpoint. Invalid bounds are rejected before consuming RNG
 * state or modifying the matrix. Matrix storage must not overlap the RNG.
 */
ml_status mat_fill_uniform_random(mat_t m, ml_rng* rng, f32 low, f32 high);

/*
 * Gather rows from an embedding table by index:
 *   out[i, :] = table[indices[i], :]
 *
 * table is (vocab_size x d_embed). out must be pre-allocated with
 * out.rows == index_count and out.cols == table.cols. Every entry of
 * indices must be < table.rows.
 * out must not overlap table or the index byte range. The table must contain
 * only finite values. All indices and table values are validated before out
 * is modified.
 */
ml_status mat_embedding_lookup(mat_t out,
                               mat_t table,
                               const uint8_t* indices,
                               size_t index_count);

/*
 * Backward pass for mat_embedding_lookup: scatter-add the incoming
 * gradient rows back into the table rows that were read, accumulating
 * when the same index appears more than once in indices:
 *   d_table[indices[i], :] += d_out[i, :]  for each i
 *
 * d_table is not zeroed by this function; the caller must zero it first
 * (e.g. via mat_zero) if a fresh-per-step gradient is wanted, mirroring
 * how mat_axpy_inplace leaves accumulation policy to the caller.
 *
 * d_out must be pre-allocated with d_out.rows == index_count and
 * d_out.cols == d_table.cols. Every entry of indices must be < d_table.rows.
 * d_table must not overlap d_out or the index byte range. d_out and indices
 * are both read-only and may overlap one another. Both matrices must contain
 * only finite values.
 * Repeated-index updates are accumulated in double precision and every final
 * table value must fit finite f32. All updates are preflighted before any
 * accumulation is committed.
 */
ml_status mat_embedding_backward(mat_t d_table,
                                 const uint8_t* indices,
                                 size_t index_count,
                                 mat_t d_out);

/*
 * Row-wise LayerNorm, out-of-place: for each row of x, normalize to zero
 * mean / unit variance, then apply a learned per-column affine transform:
 *   mu    = mean(x[r,:])
 *   var   = mean((x[r,:] - mu)^2)          (population variance, not sample)
 *   rstd  = 1 / sqrt(var + epsilon)
 *   out[r,c] = (x[r,c] - mu) * rstd * gamma[c] + beta[c]
 *
 * Out-of-place (writes to a separate out buffer) rather than in-place: the
 * transformer backward pass needs the pre-normalization input x itself
 * (mat_layernorm_rowwise_backward recomputes mu/rstd from it directly
 * rather than caching them separately), so x must survive the forward call
 * unmodified.
 *
 * gamma and beta are per-column parameters (length x.cols), matching the
 * existing bias convention used by mat_add_bias_rowwise.
 * x, gamma, and beta must contain only finite values, and every affine output
 * must fit finite f32. All results are preflighted before out is modified.
 *
 * epsilon must be finite and > 0 -- it is what keeps rstd finite when a row is
 * constant (var == 0 exactly), so silently accepting epsilon <= 0 would
 * defeat the reason this parameter exists. There is no built-in default;
 * callers pass their own value (the model layer is expected to use the
 * standard ~1e-5 convention).
 *
 * out must be pre-allocated with the same shape as x and must not overlap x,
 * gamma, or beta. gamma and beta must be non-NULL.
 */
ml_status mat_layernorm_rowwise(mat_t out, mat_t x, const f32* gamma, const f32* beta, f32 epsilon);

/*
 * Backward pass for mat_layernorm_rowwise.
 *
 * x is the same pre-normalization input passed to the forward call (mu and
 * rstd are recomputed from it here rather than being cached separately by
 * the forward call -- an O(cols) recomputation per row, cheap relative to
 * the rest of the backward pass, that keeps the forward call's signature
 * simple). gamma is the same per-column scale used forward. dy is the
 * incoming gradient from downstream, shaped like x/out.
 *
 * Per-row (dropping the row index for readability; N = x.cols):
 *   mu, var, rstd as in the forward pass
 *   xhat[c]      = (x[c] - mu) * rstd            (the forward pass's
 *                                                  normalized-but-not-yet-
 *                                                  affine value)
 *   dxhat[c]     = dy[c] * gamma[c]
 *   dx[c]        = rstd * (dxhat[c] - mean(dxhat) - xhat[c] * mean(dxhat[c] * xhat[c]))
 *   dgamma[c]    = sum_r dy[r,c] * xhat[r,c]        (reduced over rows/batch)
 *   dbeta[c]     = sum_r dy[r,c]                     (reduced over rows/batch)
 *
 * The dx formula is the standard LayerNorm backward derivation (mu and var
 * are themselves functions of every x[c] in the row, so their gradient
 * contributions -- the mean(dxhat) and mean(dxhat*xhat) terms -- cannot be
 * dropped the way a simpler elementwise backward could). It is verified in
 * this codebase via numerical gradient checking (finite differences)
 * rather than a hand-derived known-answer test, since a hand computation
 * here would be easy to get subtly wrong.
 *
 * dx must be pre-allocated with the same shape as x/dy and must not overlap
 * either input or any feature-vector buffer. dgamma and dbeta must be distinct
 * pre-allocated buffers of length x.cols and must not overlap one another,
 * gamma, x, dy, or dx; both are OVERWRITTEN (not accumulated), matching
 * mat_bias_grad_rowwise's convention for a column-wise reduction over the
 * batch dimension. Their row reductions accumulate in double precision before
 * being cast to f32.
 *
 * epsilon must match the epsilon used in the corresponding forward call
 * (same finite and > 0 requirement).
 * x, dy, and gamma must contain only finite values. Every intermediate and
 * final dx/dgamma/dbeta value must be finite and fit f32. Validation, numeric,
 * or scratch-allocation failure leaves every output unchanged.
 */
ml_status mat_layernorm_rowwise_backward(mat_t dx,
                                         f32* dgamma,
                                         f32* dbeta,
                                         mat_t x,
                                         const f32* gamma,
                                         mat_t dy,
                                         f32 epsilon);

/*
 * Causal scaled dot-product attention over a single sequence:
 *   S = (Q @ K^T) / sqrt(d_head)
 *   S[i,j] = -INFINITY for j > i             (causal mask: position i may
 *                                              only attend to positions
 *                                              <= i, never the future)
 *   A = softmax_rowwise(S)
 *   out = A @ V
 *
 * q, k must share the same column count (d_head, the dot-product
 * dimension); v and out must share the same column count (d_v, the
 * output/value dimension -- not required to equal d_head, though this
 * project's v1 always uses d_head == d_v). q, k, v, and out must all share
 * the same row count (seq_len, the sequence length).
 *
 * Named "self" because this project only ever calls it with Q/K/V derived
 * from the same normalized input (decoder-only self-attention), but the
 * primitive itself is agnostic to where Q/K/V come from -- nothing here
 * assumes they share an origin.
 *
 * Batching: this operates on one sequence (one 2D Q/K/V triple) at a time,
 * consistent with mat_t being strictly 2D. A batch of independent
 * sequences is handled by the model layer looping over this call once per
 * batch item, the same way mat_matmul has no built-in batch dimension.
 *
 * out must be pre-allocated with out.rows == q.rows and out.cols == v.cols,
 * and must not alias q, k, or v. The input matrices may alias one another.
 * q, k, and v must contain only finite values. Every unmasked scaled score and
 * final output must fit finite f32; numeric failure leaves out unchanged.
 * Failure to allocate the internal attention-weight scratch matrix returns
 * ML_STATUS_ERROR and leaves out unchanged.
 */
ml_status mat_causal_self_attention(mat_t out, mat_t q, mat_t k, mat_t v);

/* Allocate once per sequence/head shape, reuse across calls, then free.
 * Owns six buffers (three N*N, two N*d_head, one N*d_v), no transposes.
 * init requires fresh/empty storage. A workspace is not thread-safe.
 * All external buffers and workspace storage must be disjoint. */
typedef struct {
    mat_t attn, d_attn, d_scores, dq, dk, dv;
    const f32* cached_q;
    const f32* cached_k;
    int cache_valid;
} mat_attention_workspace;
ml_status mat_attention_workspace_init(mat_attention_workspace* ws, int seq_len, int d_head, int d_v);
void mat_attention_workspace_free(mat_attention_workspace* ws);
ml_status mat_causal_self_attention_with_workspace(mat_t out, mat_t q, mat_t k, mat_t v,
                                                   mat_attention_workspace* ws);
/* reuse_cached=1 requires a successful forward on this workspace and the same
 * unchanged q/k buffers. Caller must use 0 after modifying q/k. No allocations
 * occur in either workspace compute entry point. */
ml_status mat_causal_self_attention_backward_with_workspace(mat_t dq, mat_t dk, mat_t dv,
    mat_t q, mat_t k, mat_t v, mat_t dout, mat_attention_workspace* ws, int reuse_cached);

/*
 * Backward pass for mat_causal_self_attention.
 *
 * Recomputes the attention weights A from q/k internally (same
 * recompute-not-cache choice as mat_layernorm_rowwise_backward) rather
 * than requiring the forward call to have cached them.
 *
 * Standard attention backward derivation, given dout (dL/dout, shaped like
 * the forward out: q.rows x v.cols):
 *   dV          = A^T @ dout
 *   dA          = dout @ V^T
 *   dS          = softmax_backward(A, dA)     (mat_softmax_rowwise_backward;
 *                                               zero at every causally-
 *                                               masked position, since A is
 *                                               zero there)
 *   d_raw_scores = dS / sqrt(d_head)           (undoes forward's scale)
 *   dQ          = d_raw_scores @ K
 *   dK          = d_raw_scores^T @ Q
 *
 * dq, dk, dv must be distinct pre-allocated matrices with the same shapes as
 * q, k, v respectively, and must not alias q, k, v, or dout. dout must be
 * shaped q.rows x v.cols (the forward out's shape). Same row/column shape
 * relationships between q/k/v as mat_causal_self_attention.
 * q, k, v, and dout must contain only finite values.
 * All three gradients are computed in private storage and committed together.
 * Any validation, numeric, or scratch-allocation failure leaves dq/dk/dv
 * unchanged and frees every internal allocation.
 */
ml_status mat_causal_self_attention_backward(mat_t dq, mat_t dk, mat_t dv,
                                             mat_t q, mat_t k, mat_t v,
                                             mat_t dout);

stats_t stats_f32(const f32* x, size_t n);
int all_finite_f32(const f32* x, size_t n);

#endif
