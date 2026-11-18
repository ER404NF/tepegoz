#ifndef ML_TRANSFORMER_INFER_H
#define ML_TRANSFORMER_INFER_H

#include <stddef.h>
#include <stdint.h>

#include "ml_cli.h"
#include "ml_status.h"
#include "ml_transformer.h"

typedef struct {
    /* Backward-compatible names: one cache session initialization and one
     * reusable-state transition for every generated token after the first. */
    size_t workspace_initializations;
    size_t workspace_reuses;
    size_t cache_resets;
    size_t cache_prefill_tokens;
    size_t cache_incremental_tokens;
} ml_transformer_infer_stats;

/*
 * Incremental inference cache. K/V storage is logically indexed as
 * [layer, head, position, d_head]. The cache borrows `model`, which must remain
 * alive with the same configuration until free. Parameter mutation requires an
 * immediate reset before the next append. `storage` is owned by the cache and
 * must not be accessed by callers.
 */
typedef struct {
    ml_transformer_config config;
    const ml_transformer* model;
    size_t length;
    size_t storage_count;
    ml_transformer_allocator allocator;
    f32* storage;
} ml_transformer_kv_cache;

void ml_transformer_kv_cache_set_empty(ml_transformer_kv_cache* cache);
int ml_transformer_kv_cache_is_valid(const ml_transformer_kv_cache* cache,
                                     const ml_transformer* model);

/* Exact owned f32 arena required by the current cache, including incremental
 * scratch. Inputs are validated with the same checked formula as init. The
 * output is unchanged on failure. */
ml_status ml_transformer_kv_cache_element_count(
    const ml_transformer_config* config,
    size_t* output_count);
ml_status ml_transformer_kv_cache_byte_size(
    const ml_transformer_config* config,
    size_t* output_bytes);

/* Destination must be byte-exact empty. It remains unchanged on failure. */
ml_status ml_transformer_kv_cache_init(ml_transformer_kv_cache* cache,
                                       const ml_transformer* model);
/* Optional allocator follows ml_transformer_allocator's paired-hook contract. */
ml_status ml_transformer_kv_cache_init_with_allocator(
    ml_transformer_kv_cache* cache,
    const ml_transformer* model,
    const ml_transformer_allocator* allocator);
void ml_transformer_kv_cache_free(ml_transformer_kv_cache* cache);

/*
 * Invalidate all cached positions while retaining the allocation and borrowed
 * model. This is required after model mutation and on context rollover.
 */
ml_status ml_transformer_kv_cache_reset(ml_transformer_kv_cache* cache,
                                        const ml_transformer* model);

/*
 * Append `token` at the current cache position and return its 1x256 logits.
 * The cache must not already be full. `logits` must be disjoint from the cache
 * and model ownership graphs. On failure, cache length, cached K/V, and logits
 * are unchanged. No allocation occurs after init.
 */
ml_status ml_transformer_kv_cache_append(ml_transformer_kv_cache* cache,
                                         const ml_transformer* model,
                                         uint8_t token,
                                         mat_t logits);

ml_status ml_transformer_roll_context(uint8_t* context,
                                      size_t* context_length,
                                      size_t capacity,
                                      uint8_t token);

ml_status ml_transformer_generate_bytes(const ml_cli_config* config,
                                        const uint8_t* prompt,
                                        size_t prompt_length,
                                        uint8_t* output,
                                        size_t output_capacity,
                                        size_t* out_count);

/*
 * Diagnostic form used by allocation-count regressions. Output, out_count,
 * and stats are committed only after complete successful generation; all are
 * unchanged on failure. One cache allocation is reused; a full-window rollover
 * resets and prefills because learned absolute positions change after shifting.
 */
ml_status ml_transformer_generate_bytes_with_stats(
    const ml_cli_config* config,
    const uint8_t* prompt,
    size_t prompt_length,
    uint8_t* output,
    size_t output_capacity,
    size_t* out_count,
    ml_transformer_infer_stats* stats);

ml_status ml_transformer_generate(const ml_cli_config* config,
                                  uint8_t* output,
                                  size_t output_capacity,
                                  size_t* out_count);

#endif
