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
#define ML_DATASET_MANIFEST_RECORD_FORMAT_VERSION 1u
#define ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE 1388u
#define ML_DATASET_MANIFEST_FORMAT_VERSION 1u
#define ML_DATASET_MANIFEST_HEADER_SIZE 24u
#define ML_DATASET_MANIFEST_FOOTER_SIZE ML_SHA256_DIGEST_SIZE
#define ML_DATASET_MANIFEST_MAX_FILE_BYTES (256u * 1024u * 1024u)
#define ML_DATASET_MANIFEST_MAX_RECORDS \
    ((ML_DATASET_MANIFEST_MAX_FILE_BYTES - ML_DATASET_MANIFEST_HEADER_SIZE - \
      ML_DATASET_MANIFEST_FOOTER_SIZE) / \
     ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE)

/* Deterministic, process-global I/O fault seam for the sequential test suite. */
typedef enum {
    ML_DATASET_MANIFEST_FAULT_NONE = 0,
    ML_DATASET_MANIFEST_FAULT_OPEN,
    ML_DATASET_MANIFEST_FAULT_ALLOCATE,
    ML_DATASET_MANIFEST_FAULT_READ,
    ML_DATASET_MANIFEST_FAULT_WRITE,
    ML_DATASET_MANIFEST_FAULT_FLUSH,
    ML_DATASET_MANIFEST_FAULT_SYNC,
    ML_DATASET_MANIFEST_FAULT_CLOSE,
    ML_DATASET_MANIFEST_FAULT_REPLACE,
    ML_DATASET_MANIFEST_FAULT_AFTER_REPLACE,
    ML_DATASET_MANIFEST_FAULT_DIRECTORY_SYNC,
    ML_DATASET_MANIFEST_FAULT_DIRECTORY_CLOSE,
    ML_DATASET_MANIFEST_FAULT_CLEANUP
} ml_dataset_manifest_fault;

/* occurrence is one-based. Always reset after a fault-injection test. */
void ml_dataset_manifest_test_set_fault(ml_dataset_manifest_fault fault,
                                        size_t occurrence);
void ml_dataset_manifest_test_reset_fault(void);

/* Comparisons performed by the most recent indexed audit; test-only evidence. */
size_t ml_dataset_manifest_test_last_index_comparisons(void);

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
 * Canonical fixed-size TEZR v1 little-endian record encoding. The format binds
 * explicit string lengths, SHA-256, byte size, the exact TEZK tokenizer
 * descriptor, filter version, split, zero-padded fixed strings, and a CRC32C
 * over all preceding bytes. Buffers and size outputs must be disjoint from all
 * inputs. Every failure preserves output bytes and scalar outputs.
 */
ml_status ml_dataset_manifest_record_serialize(
    const ml_dataset_manifest_record* record,
    uint8_t* output,
    size_t output_capacity,
    size_t* output_size);

ml_status ml_dataset_manifest_record_deserialize(
    ml_dataset_manifest_record* output,
    const uint8_t* input,
    size_t input_size);

/* Compute 24 + record_count*1388 + 32 with checked size_t arithmetic. */
ml_status ml_dataset_manifest_serialized_size(size_t record_count,
                                              size_t* output_size);

/*
 * Canonical TEZM v1 container. The input must pass manifest policy validation.
 * Records are emitted in ascending source-byte order, independent of caller
 * order, and a SHA-256 footer authenticates the header plus encoded records.
 * All input/output ranges must be disjoint. Failure preserves output and size.
 */
ml_status ml_dataset_manifest_serialize(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    uint8_t* output,
    size_t output_capacity,
    size_t* output_size);

/*
 * Compute the canonical TEZM footer SHA-256 without materializing the complete
 * container. Input order is irrelevant. The manifest must pass the accepted
 * policy gate. Failure preserves output_digest.
 */
ml_status ml_dataset_manifest_compute_identity(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    uint8_t output_digest[ML_SHA256_DIGEST_SIZE]);

/*
 * Decode a canonical, policy-valid TEZM v1 container into caller storage.
 * record_capacity is measured in records. Failure preserves every output
 * record and output_count; success publishes records in canonical source order.
 */
ml_status ml_dataset_manifest_deserialize(
    ml_dataset_manifest_record* output_records,
    size_t record_capacity,
    size_t* output_count,
    const uint8_t* input,
    size_t input_size);

/*
 * Transactionally publish a canonical TEZM file. The input must pass the same
 * policy validation as ml_dataset_manifest_serialize. All validation and size
 * checks precede filesystem mutation. Atomic same-directory replacement is the
 * publication commit point. Every failure returned before that point preserves
 * an existing destination and removes the implementation-owned temporary file.
 * Once replacement succeeds, this function returns ML_STATUS_OK even if a
 * subsequent POSIX parent-directory sync/close reports an error: the new file
 * is already externally visible and must never be reported as "not published".
 * ML_STATUS_OK therefore certifies publication, not physical power-loss
 * durability. File data is flushed and platform-synchronized before replace;
 * physical power-loss survival remains outside this software contract.
 */
ml_status ml_dataset_manifest_save_file(
    const char* path,
    const ml_dataset_manifest_record* records,
    size_t record_count);

/*
 * Load and authenticate one bounded canonical TEZM file. record_capacity is in
 * records. Failure, including open/read/close errors or malformed file content,
 * preserves every output record and output_count. The output ranges and path
 * string must be pairwise disjoint.
 */
ml_status ml_dataset_manifest_load_file(
    const char* path,
    ml_dataset_manifest_record* output_records,
    size_t record_capacity,
    size_t* output_count);

/*
 * Ownership-returning form for callers that cannot know record count before
 * authenticating the file. *output_records must be NULL and *output_count 0.
 * Success returns one heap array released by ml_dataset_manifest_records_free.
 * Every failure preserves the exact-empty outputs.
 */
ml_status ml_dataset_manifest_load_alloc(
    const char* path,
    ml_dataset_manifest_record** output_records,
    size_t* output_count);

void ml_dataset_manifest_records_free(ml_dataset_manifest_record* records);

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
