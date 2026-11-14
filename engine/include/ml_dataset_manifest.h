#ifndef ML_DATASET_MANIFEST_H
#define ML_DATASET_MANIFEST_H

#include <stddef.h>
#include <stdint.h>

#include "ml_sha256.h"
#include "ml_status.h"
#include "ml_tokenizer.h"

#define ML_DATASET_SOURCE_MAX 1024u
#define ML_DATASET_AUTHORIZATION_MAX 256u
#define ML_DATASET_FILTER_VERSION 1u

typedef enum {
    ML_DATASET_SPLIT_TRAIN = 1,
    ML_DATASET_SPLIT_VALIDATION = 2,
    ML_DATASET_SPLIT_TEST = 3
} ml_dataset_split;

typedef struct {
    char source[ML_DATASET_SOURCE_MAX];
    char authorization[ML_DATASET_AUTHORIZATION_MAX];
    uint8_t sha256[ML_SHA256_DIGEST_SIZE];
    uint64_t byte_size;
    ml_tokenizer tokenizer;
    uint32_t filter_version;
    uint32_t split;
} ml_dataset_manifest_record;

typedef struct {
    uint64_t record_count;
    uint64_t split_records[3];
    uint64_t split_bytes[3];
    uint64_t exact_duplicate_pairs;
    uint64_t cross_split_duplicate_pairs;
    uint64_t duplicate_source_pairs;
    uint64_t tokenizer_mismatch_records;
    uint64_t filter_version_mismatch_records;
} ml_dataset_manifest_audit;

/* Exact all-zero empty state. NULL is a no-op. */
void ml_dataset_manifest_record_set_empty(ml_dataset_manifest_record* record);

/* Return nonzero only for a structurally canonical record. */
int ml_dataset_manifest_record_is_valid(const ml_dataset_manifest_record* record);

/*
 * Construct a record from an in-memory source. source and authorization are
 * required non-empty UTF-8-agnostic byte strings terminated by NUL. Content is
 * hashed exactly as supplied. All inputs must be disjoint from output. Failure
 * preserves an existing output record.
 */
ml_status ml_dataset_manifest_record_from_bytes(
    ml_dataset_manifest_record* output,
    const char* source,
    const char* authorization,
    const uint8_t* content,
    size_t content_size,
    const ml_tokenizer* tokenizer,
    uint32_t filter_version,
    ml_dataset_split split);

/* Same contract, with source also used as the binary file path. */
ml_status ml_dataset_manifest_record_from_file(
    ml_dataset_manifest_record* output,
    const char* source,
    const char* authorization,
    const ml_tokenizer* tokenizer,
    uint32_t filter_version,
    ml_dataset_split split);

/*
 * Audit canonical records. Exact identity is equal byte count plus SHA-256.
 * A duplicate assigned to different splits is also contamination. Structural
 * failure preserves output; a valid audit always publishes, including policy
 * violations.
 */
ml_status ml_dataset_manifest_audit_records(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_manifest_audit* output);

/*
 * Require non-empty-byte train, validation, and test partitions, one tokenizer
 * and filter version, unique source identifiers, and no exact duplicates.
 * Publishes the audit for structurally valid inputs; returns ML_STATUS_INVALID_STATE
 * when policy rejects the manifest.
 */
ml_status ml_dataset_manifest_validate(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_manifest_audit* output);

#endif
