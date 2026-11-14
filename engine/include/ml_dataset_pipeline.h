#ifndef ML_DATASET_PIPELINE_H
#define ML_DATASET_PIPELINE_H

#include <stddef.h>
#include <stdint.h>

#include "ml_dataset_manifest.h"
#include "ml_status.h"
#include "top_dataset.h"

#define ML_DATASET_POLICY_VERSION 1u
#define ML_DATASET_IN_MEMORY_MAX_BYTES (256u * 1024u * 1024u)
#define ML_DATASET_SHARD_PLAN_VERSION 1u

typedef enum {
    ML_DATASET_REASON_ACCEPTED = 0,
    ML_DATASET_REASON_EMPTY_SOURCE = 1,
    ML_DATASET_REASON_DUPLICATE_SOURCE = 2,
    ML_DATASET_REASON_EXACT_DUPLICATE = 3,
    ML_DATASET_REASON_NEAR_DUPLICATE = 4,
    ML_DATASET_REASON_EVALUATION_CONTAMINATION = 5,
    ML_DATASET_REASON_INVALID_UTF8 = 6,
    ML_DATASET_REASON_LANGUAGE_UNDETERMINED = 7,
    ML_DATASET_REASON_LOW_QUALITY = 8,
    ML_DATASET_REASON_UNSAFE_CONTENT = 9,
    ML_DATASET_REASON_PERSONAL_DATA = 10,
    ML_DATASET_REASON_COUNT = 11
} ml_dataset_reason;

typedef struct {
    uint32_t reason;
    uint8_t normalized_sha256[ML_SHA256_DIGEST_SIZE];
} ml_dataset_policy_outcome;

typedef struct {
    uint32_t policy_version;
    uint32_t filter_version;
    uint64_t input_sources;
    uint64_t input_bytes;
    uint64_t accepted_sources;
    uint64_t accepted_bytes;
    uint64_t rejected_sources;
    uint64_t rejected_bytes;
    uint64_t split_records[3];
    uint64_t split_bytes[3];
    uint64_t split_tokens[3];
    uint64_t reason_sources[ML_DATASET_REASON_COUNT];
    uint64_t reason_bytes[ML_DATASET_REASON_COUNT];
    uint64_t shard_count;
    uint64_t split_shards[3];
    uint64_t split_shard_bytes[3];
} ml_dataset_reconciliation;

typedef struct {
    size_t record_index;
    uint32_t split;
    uint32_t ordinal;
    uint64_t seed;
    uint64_t byte_size;
    uint8_t order_key[ML_SHA256_DIGEST_SIZE];
    uint8_t identity[ML_SHA256_DIGEST_SIZE];
} ml_dataset_shard;

const char* ml_dataset_reason_to_string(ml_dataset_reason reason);

/* Deterministic allocation-failure seam for the sequential focused suite. */
void ml_dataset_pipeline_test_fail_allocation(size_t occurrence);
void ml_dataset_pipeline_test_reset_faults(void);

/*
 * Evaluate structurally valid candidate records in canonical source order.
 * Each source is streamed in fixed memory, and its exact byte count and SHA-256
 * must still match the record. I/O, identity mismatch, invalid arguments, and
 * allocation failure preserve every caller output and prevent publication.
 *
 * Policy v1 requires canonical byte-tokenizer/filter identity, valid UTF-8,
 * at least eight bytes, at least one ASCII letter, no non-whitespace ASCII
 * controls, and at least 80% printable-or-whitespace bytes. It rejects two
 * fixed case-insensitive unsafe phrases and email-shaped personal data.
 * Near-duplicate identity is SHA-256 over ASCII-lowercased content with ASCII
 * whitespace collapsed and trimmed. This detects formatting-only duplicates;
 * it is not semantic similarity or a complete safety/privacy classifier.
 *
 * Duplicate resolution is independent of caller order. Test outranks
 * validation, which outranks train; within a split, source-byte order wins.
 * Cross-split exact or near duplicates reject the lower-priority record as
 * evaluation contamination. Outcomes are returned in caller input order.
 */
ml_status ml_dataset_policy_evaluate(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_policy_outcome* outcomes,
    size_t outcome_capacity,
    ml_dataset_reconciliation* reconciliation);

/*
 * Reauthenticate/evaluate candidates, retain only accepted records, sort them
 * by source bytes, and require the result to pass the accepted-manifest policy.
 * accepted_capacity must be at least record_count so capacity is validated
 * before source I/O. Failure preserves accepted_records, accepted_count, and
 * reconciliation. The resulting records can be published with
 * ml_dataset_manifest_save_file.
 */
ml_status ml_dataset_build_accepted_manifest(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_manifest_record* accepted_records,
    size_t accepted_capacity,
    size_t* accepted_count,
    ml_dataset_reconciliation* reconciliation);

/*
 * Bounded compatibility adapter for the current in-memory trainers. Accepted
 * records are revalidated and reauthenticated while each source is streamed
 * directly into a staged allocation. The final layout is train, validation,
 * test; sources within each partition are ordered by source bytes. Success
 * atomically replaces an exact-empty or valid prior dataset. Failure preserves
 * it. The explicit 256 MiB cap prevents this adapter from becoming the
 * production large-corpus path; larger builds must use deterministic shards.
 */
ml_status ml_dataset_materialize_top_dataset(
    const ml_dataset_manifest_record* accepted_records,
    size_t record_count,
    top_dataset* output);

/*
 * Treat each authenticated accepted source as one immutable logical shard.
 * accepted_records must be in strict canonical source order. A nonzero seed
 * produces a deterministic split-local order key; test, validation, and train
 * remain separate. Shard identity binds the seed, split, ordinal, and complete
 * TEZR record. Failure preserves shards, shard_count, and reconciliation.
 */
ml_status ml_dataset_build_shard_plan(
    const ml_dataset_manifest_record* accepted_records,
    size_t record_count,
    uint64_t seed,
    ml_dataset_shard* shards,
    size_t shard_capacity,
    size_t* shard_count,
    ml_dataset_reconciliation* reconciliation);

/*
 * Sample one next-token window uniformly across all valid windows in the
 * selected split without crossing a source/shard boundary. The selected source
 * is streamed and fully reauthenticated before context, target, or RNG state
 * is committed. This correctness reference is O(source bytes) per sample and
 * deliberately favors bounded memory and integrity over throughput.
 */
ml_status ml_dataset_sample_shards(
    const ml_dataset_manifest_record* accepted_records,
    size_t record_count,
    const ml_dataset_shard* shards,
    size_t shard_count,
    top_dataset_partition partition,
    ml_rng* rng,
    size_t context_size,
    uint8_t* context,
    size_t context_capacity,
    uint8_t* target);

#endif
