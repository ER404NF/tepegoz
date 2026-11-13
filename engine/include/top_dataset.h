#ifndef TOP_DATASET_H
#define TOP_DATASET_H

#include <stddef.h>
#include <stdint.h>

#include "ml_rng.h"
#include "ml_status.h"
#include "ml_tokenizer.h"

/*
 * Raw byte-level dataset.
 *
 * tokens:
 * - Owns heap memory allocated by top_dataset_load_bytes.
 * - Each byte is one token.
 *
 * n:
 * - Total number of byte tokens.
 *
 * train_n / val_n:
 * - Deterministic split sizes.
 * - If both are 0, sampling treats the full dataset as train data.
 */
typedef struct {
    uint8_t* tokens;
    size_t n;
    size_t train_n;
    size_t val_n;
    /* Canonical identity for tokens. Empty when the dataset is empty. */
    ml_tokenizer tokenizer;
} top_dataset;

/*
 * Byte-level supervised batch.
 *
 * x:
 * - Size B * ctx.
 * - Row b contains ctx context bytes.
 *
 * y:
 * - Size B.
 * - y[b] is the next byte after row b's context.
 */
typedef struct {
    uint8_t* x;
    uint8_t* y;
    int B;
    int ctx;
} top_batch_u8;

void top_dataset_set_empty(top_dataset* ds);
/*
 * Accepts either the exact empty state or a non-empty allocation with a
 * canonical tokenizer and either no split or one exact train/validation split.
 */
int top_dataset_is_valid(const top_dataset* ds);
/*
 * Load a non-empty byte file. ds must own no allocation on entry (fresh
 * storage or exact empty state), and ds object storage must not overlap the
 * complete NUL-terminated path string. Every failure with non-NULL ds leaves
 * it in the exact empty state, except an object/path-overlap rejection occurs
 * before either range is modified.
 */
ml_status top_dataset_load_bytes(top_dataset* ds, const char* path);
void top_dataset_free(top_dataset* ds);
ml_status top_dataset_split(top_dataset* ds, double train_frac);

void top_batch_set_empty(top_batch_u8* batch);
/*
 * Allocate a zeroed batch. batch must own no allocations on entry (fresh
 * storage or exact empty state). Every failure with non-NULL batch leaves it
 * in the exact empty state.
 */
ml_status top_batch_alloc(top_batch_u8* batch, int B, int ctx);
void top_batch_free(top_batch_u8* batch);

/*
 * Sample each row uniformly from every valid next-token window in the selected
 * split. Rejection sampling removes modulo bias for arbitrary window counts.
 * B*ctx must fit size_t. Dataset metadata, RNG state, batch metadata, dataset
 * tokens, x, and y byte ranges must all be pairwise disjoint. is_train must be
 * exactly 0 or 1. All structural validation occurs before RNG or output mutation.
 */
ml_status top_dataset_sample_batch(const top_dataset* ds,
                                   ml_rng* rng,
                                   int is_train,
                                   top_batch_u8* out_batch);

#endif
