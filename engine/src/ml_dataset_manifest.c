#include "ml_dataset_manifest.h"

#include <string.h>

_Static_assert(sizeof(size_t) <= sizeof(uint64_t),
               "manifest sizes require size_t to fit in uint64_t");

static int manifest_split_is_valid(uint32_t split) {
    return split == (uint32_t)ML_DATASET_SPLIT_TRAIN ||
           split == (uint32_t)ML_DATASET_SPLIT_VALIDATION ||
           split == (uint32_t)ML_DATASET_SPLIT_TEST;
}

static int manifest_bounded_string_length(const char* value,
                                          size_t capacity,
                                          size_t* length) {
    size_t i;
    if (value == NULL || length == NULL) return 0;
    for (i = 0u; i < capacity; ++i) {
        if (value[i] == '\0') {
            *length = i;
            return i > 0u;
        }
    }
    return 0;
}

static int manifest_fixed_string_is_canonical(const char* value,
                                              size_t capacity) {
    size_t length;
    size_t i;
    if (!manifest_bounded_string_length(value, capacity, &length)) return 0;
    for (i = length + 1u; i < capacity; ++i) {
        if (value[i] != '\0') return 0;
    }
    return 1;
}

static int manifest_ranges_overlap(const void* a, size_t a_size,
                                   const void* b, size_t b_size) {
    uintptr_t a_start;
    uintptr_t b_start;
    if (a == NULL || b == NULL || a_size == 0u || b_size == 0u) return 0;
    a_start = (uintptr_t)a;
    b_start = (uintptr_t)b;
    if (a_size > UINTPTR_MAX - a_start || b_size > UINTPTR_MAX - b_start) return 1;
    return a_start < b_start + b_size && b_start < a_start + a_size;
}

static int manifest_tokenizers_equal(const ml_tokenizer* a,
                                     const ml_tokenizer* b) {
    return a != NULL && b != NULL &&
           a->version == b->version && a->kind == b->kind &&
           a->vocab_size == b->vocab_size && a->bos_token == b->bos_token &&
           a->eos_token == b->eos_token && a->pad_token == b->pad_token &&
           a->unk_token == b->unk_token;
}

void ml_dataset_manifest_record_set_empty(ml_dataset_manifest_record* record) {
    if (record != NULL) memset(record, 0, sizeof(*record));
}

int ml_dataset_manifest_record_is_valid(const ml_dataset_manifest_record* record) {
    return record != NULL &&
           manifest_fixed_string_is_canonical(record->source,
                                              sizeof(record->source)) &&
           manifest_fixed_string_is_canonical(record->authorization,
                                              sizeof(record->authorization)) &&
           ml_tokenizer_is_valid(&record->tokenizer) &&
           record->filter_version > 0u && manifest_split_is_valid(record->split);
}

static ml_status manifest_record_prepare(
    ml_dataset_manifest_record* output,
    const char* source,
    const char* authorization,
    const ml_tokenizer* tokenizer,
    uint32_t filter_version,
    ml_dataset_split split,
    ml_dataset_manifest_record* prepared) {
    size_t source_length;
    size_t authorization_length;
    if (output == NULL || prepared == NULL ||
        !manifest_bounded_string_length(source, ML_DATASET_SOURCE_MAX,
                                        &source_length) ||
        !manifest_bounded_string_length(authorization,
                                        ML_DATASET_AUTHORIZATION_MAX,
                                        &authorization_length) ||
        !ml_tokenizer_is_valid(tokenizer) || filter_version == 0u ||
        !manifest_split_is_valid((uint32_t)split) ||
        manifest_ranges_overlap(output, sizeof(*output), source,
                                source_length + 1u) ||
        manifest_ranges_overlap(output, sizeof(*output), authorization,
                                authorization_length + 1u) ||
        manifest_ranges_overlap(output, sizeof(*output), tokenizer,
                                sizeof(*tokenizer))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    ml_dataset_manifest_record_set_empty(prepared);
    memcpy(prepared->source, source, source_length + 1u);
    memcpy(prepared->authorization, authorization, authorization_length + 1u);
    prepared->tokenizer = *tokenizer;
    prepared->filter_version = filter_version;
    prepared->split = (uint32_t)split;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_record_from_bytes(
    ml_dataset_manifest_record* output,
    const char* source,
    const char* authorization,
    const uint8_t* content,
    size_t content_size,
    const ml_tokenizer* tokenizer,
    uint32_t filter_version,
    ml_dataset_split split) {
    ml_dataset_manifest_record prepared;
    ml_status status = manifest_record_prepare(output, source, authorization,
                                               tokenizer, filter_version, split,
                                               &prepared);
    if (status != ML_STATUS_OK || (content == NULL && content_size > 0u) ||
        manifest_ranges_overlap(output, sizeof(*output), content, content_size)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = ml_sha256_digest(content, content_size, prepared.sha256);
    if (status != ML_STATUS_OK) return status;
    prepared.byte_size = (uint64_t)content_size;
    *output = prepared;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_record_from_file(
    ml_dataset_manifest_record* output,
    const char* source,
    const char* authorization,
    const ml_tokenizer* tokenizer,
    uint32_t filter_version,
    ml_dataset_split split) {
    ml_dataset_manifest_record prepared;
    ml_status status = manifest_record_prepare(output, source, authorization,
                                               tokenizer, filter_version, split,
                                               &prepared);
    if (status != ML_STATUS_OK) return status;
    status = ml_sha256_file(source, prepared.sha256, &prepared.byte_size);
    if (status != ML_STATUS_OK) return status;
    *output = prepared;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_audit_records(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_manifest_audit* output) {
    ml_dataset_manifest_audit audit;
    size_t i;
    if (records == NULL || output == NULL || record_count == 0u ||
        record_count > SIZE_MAX / sizeof(*records) ||
        manifest_ranges_overlap(records, record_count * sizeof(*records),
                                output, sizeof(*output))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    memset(&audit, 0, sizeof(audit));
    audit.record_count = (uint64_t)record_count;
    for (i = 0u; i < record_count; ++i) {
        const size_t split_index = (size_t)records[i].split - 1u;
        size_t j;
        if (!ml_dataset_manifest_record_is_valid(&records[i]) ||
            audit.split_records[split_index] == UINT64_MAX ||
            audit.split_bytes[split_index] > UINT64_MAX - records[i].byte_size) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        ++audit.split_records[split_index];
        audit.split_bytes[split_index] += records[i].byte_size;
        if (i > 0u &&
            !manifest_tokenizers_equal(&records[i].tokenizer,
                                       &records[0].tokenizer)) {
            ++audit.tokenizer_mismatch_records;
        }
        if (i > 0u && records[i].filter_version != records[0].filter_version) {
            ++audit.filter_version_mismatch_records;
        }
        for (j = 0u; j < i; ++j) {
            if (strcmp(records[i].source, records[j].source) == 0) {
                if (audit.duplicate_source_pairs == UINT64_MAX) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
                ++audit.duplicate_source_pairs;
            }
            if (records[i].byte_size == records[j].byte_size &&
                memcmp(records[i].sha256, records[j].sha256,
                       ML_SHA256_DIGEST_SIZE) == 0) {
                if (audit.exact_duplicate_pairs == UINT64_MAX) {
                    return ML_STATUS_INVALID_ARGUMENT;
                }
                ++audit.exact_duplicate_pairs;
                if (records[i].split != records[j].split) {
                    if (audit.cross_split_duplicate_pairs == UINT64_MAX) {
                        return ML_STATUS_INVALID_ARGUMENT;
                    }
                    ++audit.cross_split_duplicate_pairs;
                }
            }
        }
    }
    *output = audit;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_validate(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_manifest_audit* output) {
    ml_dataset_manifest_audit audit;
    ml_status status = ml_dataset_manifest_audit_records(records, record_count,
                                                         &audit);
    if (status != ML_STATUS_OK) return status;
    *output = audit;
    if (audit.split_records[0] == 0u || audit.split_records[1] == 0u ||
        audit.split_records[2] == 0u || audit.split_bytes[0] == 0u ||
        audit.split_bytes[1] == 0u || audit.split_bytes[2] == 0u ||
        audit.exact_duplicate_pairs != 0u ||
        audit.duplicate_source_pairs != 0u ||
        audit.tokenizer_mismatch_records != 0u ||
        audit.filter_version_mismatch_records != 0u) {
        return ML_STATUS_INVALID_STATE;
    }
    return ML_STATUS_OK;
}
