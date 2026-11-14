#ifndef TOP_DATASET_H
#define TOP_DATASET_H

#include <stddef.h>
#include <stdint.h>

#include "ml_rng.h"
#include "ml_sha256.h"
#include "ml_status.h"
#include "ml_tokenizer.h"

#define TOP_DATASET_IDENTITY_VERSION 1u
#define TOP_DATASET_IDENTITY_KIND_MANIFEST 1u

/*
 * Exact-zero means no manifest identity (the legacy raw-file path). A present
 * v1 identity binds the canonical TEZM digest plus its format/filter versions.
 * This is value-only metadata; it owns no storage.
 */
typedef struct {
    uint32_t version;
    uint32_t kind;
    uint32_t manifest_format_version;
    uint32_t filter_version;
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
} top_dataset_identity;

_Static_assert(sizeof(top_dataset_identity) == 48u,
               "dataset identity must not contain padding");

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
 * train_n / val_n / test_n:
 * - Deterministic split sizes.
 * - If all are 0, sampling treats the full dataset as train data.
 * - Legacy two-way splits have test_n == 0.
 */
typedef struct {
    uint8_t* tokens;
    size_t n;
    size_t train_n;
    size_t val_n;
    size_t test_n;
    /* Canonical identity for tokens. Empty when the dataset is empty. */
    ml_tokenizer tokenizer;
    /* Exact-zero for raw-file datasets; present for manifest materialization. */
    top_dataset_identity identity;
} top_dataset;

void top_dataset_identity_set_empty(top_dataset_identity* identity);
int top_dataset_identity_is_valid(const top_dataset_identity* identity);
int top_dataset_identity_equal(const top_dataset_identity* a,
                               const top_dataset_identity* b);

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
 * canonical tokenizer, a structurally valid optional manifest identity, and
 * either no split, one exact train/validation split, or one exact
 * train/validation/test split. Every populated split is nonempty.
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
/*
 * Materialize a deterministic three-way split from positive integer weights.
 * The weight sum must fit uint32_t. Train and validation use exact integer
 * floors without n*weight overflow; test receives the remaining tokens so the
 * three sizes sum exactly to n. Rejection preserves the prior split metadata.
 */
ml_status top_dataset_split_three(top_dataset* ds,
                                  uint32_t train_weight,
                                  uint32_t validation_weight,
                                  uint32_t test_weight);

typedef enum {
    TOP_DATASET_PARTITION_TRAIN = 0,
    TOP_DATASET_PARTITION_VALIDATION = 1,
    TOP_DATASET_PARTITION_TEST = 2
} top_dataset_partition;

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

/*
 * Split-selective form of top_dataset_sample_batch. The selected partition
 * must exist and contain at least ctx + 1 tokens. Structural validation occurs
 * before RNG or output mutation.
 */
ml_status top_dataset_sample_batch_from_partition(const top_dataset* ds,
                                                  ml_rng* rng,
                                                  top_dataset_partition partition,
                                                  top_batch_u8* out_batch);

#endif
