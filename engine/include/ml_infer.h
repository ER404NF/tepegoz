#ifndef ML_INFER_H
#define ML_INFER_H

#include <stddef.h>
#include <stdint.h>

#include "ml_cli.h"
#include "ml_status.h"

/*
 * Load a model checkpoint and autoregressively generate cfg->steps bytes,
 * starting from a context window seeded with the trailing bytes of
 * cfg->prompt.
 *
 * Per-step pipeline: forward -> optional top-k mask (cfg->topk,
 * 0 = unrestricted) -> centered temperature scaling -> softmax ->
 * sample. The sampled byte is appended to the output and the context
 * window slides forward by one for the next step.
 * Temperature scaling subtracts the row maximum before dividing in double
 * precision, avoiding overflow of the reciprocal or common logit offset.
 * Top-k operates on the original logits so rounding during scaling cannot
 * introduce extra ties. Non-maximal logits may become -INFINITY (zero mass).
 *
 * Rules:
 * - cfg must be non-NULL; cfg->ckpt_path and cfg->prompt must both be
 *   non-NULL; cfg->steps must be > 0; cfg->temp must be finite and > 0;
 *   cfg->topk must be in 0..256 (0 means unrestricted);
 *   cfg->seed must be in 1..UINT32_MAX
 * - The checkpoint's own ctx (from its header) is authoritative for
 *   context-window length, not cfg->ctx -- the same way
 *   ml_model_load_checkpoint re-derives every buffer's shape from the
 *   file itself rather than trusting a caller's expectation.
 * - cfg->prompt must be at least as long as the checkpoint's ctx.
 *   Rejected rather than padded: this project has no reserved "padding"
 *   byte value (every byte 0..255 is real vocabulary), so padding would
 *   inject a synthetic byte the model was never told is not real data.
 *   Requiring a long-enough prompt is simpler and avoids that ambiguity.
 * - out_bytes must be non-NULL with capacity >= cfg->steps
 * - out_count must be non-NULL; receives the number of bytes generated
 *   (== cfg->steps on success; left untouched on failure)
 * - the cfg object, the first cfg->steps bytes of out_bytes, and out_count
 *   storage must be pairwise disjoint; overlap is rejected before mutation
 *
 * Returns ML_STATUS_ERROR if the checkpoint fails to load or any pipeline
 * step fails partway through generation (no partial output is reported
 * through out_count on failure).
 */
ml_status ml_generate(const ml_cli_config* cfg, uint8_t* out_bytes, size_t out_capacity, size_t* out_count);

/* Binary-prompt variant: cfg->prompt is ignored; prompt_bytes points to
 * prompt_length readable bytes, including embedded zero bytes. The trailing
 * checkpoint-context bytes seed generation. Other ml_generate rules apply.
 * The prompt is copied before output writes, so prompt/output overlap is safe. */
ml_status ml_generate_bytes(const ml_cli_config* cfg, const uint8_t* prompt_bytes,
                            size_t prompt_length, uint8_t* out_bytes,
                            size_t out_capacity, size_t* out_count);

#endif
