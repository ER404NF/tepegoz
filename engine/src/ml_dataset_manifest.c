#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "ml_dataset_manifest.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#define MANIFEST_PATH_LIMIT 32768u

_Static_assert(sizeof(size_t) <= sizeof(uint64_t),
               "manifest sizes require size_t to fit in uint64_t");
_Static_assert(ML_DATASET_MANIFEST_MAX_FILE_BYTES <= LONG_MAX,
               "manifest file limit must fit ftell/fseek long offsets");

static struct {
    ml_dataset_manifest_fault fault;
    size_t occurrence;
    size_t seen;
} g_manifest_fault = { ML_DATASET_MANIFEST_FAULT_NONE, 0u, 0u };

static size_t g_manifest_index_comparisons = 0u;

void ml_dataset_manifest_test_set_fault(ml_dataset_manifest_fault fault,
                                        size_t occurrence) {
    g_manifest_fault.fault = fault;
    g_manifest_fault.occurrence = occurrence;
    g_manifest_fault.seen = 0u;
}

void ml_dataset_manifest_test_reset_fault(void) {
    ml_dataset_manifest_test_set_fault(ML_DATASET_MANIFEST_FAULT_NONE, 0u);
}

size_t ml_dataset_manifest_test_last_index_comparisons(void) {
    return g_manifest_index_comparisons;
}

static int manifest_should_fail(ml_dataset_manifest_fault fault) {
    if (g_manifest_fault.fault != fault) return 0;
    ++g_manifest_fault.seen;
    return g_manifest_fault.occurrence > 0u &&
           g_manifest_fault.seen == g_manifest_fault.occurrence;
}

static int manifest_cleanup_fault_pending(void) {
    return g_manifest_fault.fault == ML_DATASET_MANIFEST_FAULT_CLEANUP &&
           g_manifest_fault.occurrence > 0u &&
           g_manifest_fault.seen + 1u == g_manifest_fault.occurrence;
}

static void* manifest_malloc(size_t size) {
    if (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_ALLOCATE)) return NULL;
    return malloc(size);
}

static int manifest_path_length(const char* path, size_t* output_length) {
    size_t i;
    if (path == NULL || output_length == NULL) return 0;
    for (i = 0u; i < MANIFEST_PATH_LIMIT; ++i) {
        if (path[i] == '\0') {
            if (i == 0u) return 0;
            *output_length = i;
            return 1;
        }
    }
    return 0;
}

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

typedef struct {
    const char* source;
    const char* authorization;
    const uint8_t* sha256;
    uint64_t byte_size;
    ml_tokenizer tokenizer;
    uint32_t filter_version;
    uint32_t split;
} manifest_index_entry;

typedef enum {
    MANIFEST_INDEX_SOURCE = 0,
    MANIFEST_INDEX_EXACT = 1
} manifest_index_key;

static int manifest_index_compare(const manifest_index_entry* entries,
                                  size_t left,
                                  size_t right,
                                  manifest_index_key key) {
    int result;
    ++g_manifest_index_comparisons;
    if (key == MANIFEST_INDEX_SOURCE) {
        return strcmp(entries[left].source, entries[right].source);
    }
    if (entries[left].byte_size < entries[right].byte_size) return -1;
    if (entries[left].byte_size > entries[right].byte_size) return 1;
    result = memcmp(entries[left].sha256, entries[right].sha256,
                    ML_SHA256_DIGEST_SIZE);
    if (result != 0) return result;
    if (entries[left].split < entries[right].split) return -1;
    if (entries[left].split > entries[right].split) return 1;
    return 0;
}

static void manifest_index_sort(const manifest_index_entry* entries,
                                size_t* indices,
                                size_t* scratch,
                                size_t count,
                                manifest_index_key key) {
    size_t* source = indices;
    size_t* destination = scratch;
    size_t width;
    size_t i;
    for (i = 0u; i < count; ++i) indices[i] = i;
    for (width = 1u; width < count;) {
        size_t left;
        for (left = 0u; left < count;) {
            const size_t middle = count - left < width ? count : left + width;
            const size_t remaining = count - middle;
            const size_t right = remaining < width ? count : middle + width;
            size_t a = left;
            size_t b = middle;
            size_t out = left;
            while (a < middle && b < right) {
                if (manifest_index_compare(entries, source[a], source[b], key) <= 0) {
                    destination[out++] = source[a++];
                } else {
                    destination[out++] = source[b++];
                }
            }
            while (a < middle) destination[out++] = source[a++];
            while (b < right) destination[out++] = source[b++];
            left = right;
        }
        {
            size_t* swap = source;
            source = destination;
            destination = swap;
        }
        if (width > count / 2u) break;
        width *= 2u;
    }
    if (source != indices) memcpy(indices, source, count * sizeof(*indices));
}

static int manifest_pair_count(size_t count, uint64_t* output) {
    uint64_t left;
    uint64_t right;
    if (output == NULL) return 0;
    if (count < 2u) {
        *output = 0u;
        return 1;
    }
    left = (uint64_t)count;
    right = left - 1u;
    if ((left & 1u) == 0u) {
        left /= 2u;
    } else {
        right /= 2u;
    }
    if (right != 0u && left > UINT64_MAX / right) return 0;
    *output = left * right;
    return 1;
}

static int manifest_audit_add_group(uint64_t* total, size_t count) {
    uint64_t pairs;
    if (!manifest_pair_count(count, &pairs) || *total > UINT64_MAX - pairs) {
        return 0;
    }
    *total += pairs;
    return 1;
}

static ml_status manifest_audit_indexed(
    const manifest_index_entry* entries,
    size_t record_count,
    ml_dataset_manifest_audit* audit,
    size_t* source_order) {
    size_t* workspace;
    size_t* indices;
    size_t* scratch;
    size_t workspace_count;
    size_t i;
    if (entries == NULL || audit == NULL || record_count == 0u ||
        record_count > SIZE_MAX / 2u ||
        (workspace_count = record_count * 2u) > SIZE_MAX / sizeof(size_t)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    workspace = (size_t*)manifest_malloc(workspace_count * sizeof(*workspace));
    if (workspace == NULL) return ML_STATUS_ERROR;
    indices = workspace;
    scratch = workspace + record_count;
    g_manifest_index_comparisons = 0u;

    manifest_index_sort(entries, indices, scratch, record_count,
                        MANIFEST_INDEX_SOURCE);
    if (source_order != NULL) {
        memcpy(source_order, indices, record_count * sizeof(*source_order));
    }
    for (i = 0u; i < record_count;) {
        size_t end = i + 1u;
        while (end < record_count &&
               strcmp(entries[indices[i]].source,
                      entries[indices[end]].source) == 0) {
            ++end;
        }
        if (!manifest_audit_add_group(&audit->duplicate_source_pairs, end - i)) {
            free(workspace);
            return ML_STATUS_INVALID_ARGUMENT;
        }
        i = end;
    }

    manifest_index_sort(entries, indices, scratch, record_count,
                        MANIFEST_INDEX_EXACT);
    for (i = 0u; i < record_count;) {
        size_t end = i + 1u;
        size_t split_counts[3] = {0u, 0u, 0u};
        uint64_t same_split_pairs = 0u;
        uint64_t group_pairs;
        while (end < record_count &&
               entries[indices[i]].byte_size == entries[indices[end]].byte_size &&
               memcmp(entries[indices[i]].sha256, entries[indices[end]].sha256,
                      ML_SHA256_DIGEST_SIZE) == 0) {
            ++end;
        }
        {
            size_t member;
            for (member = i; member < end; ++member) {
                const size_t split_index =
                    (size_t)entries[indices[member]].split - 1u;
                if (split_index >= 3u || split_counts[split_index] == SIZE_MAX) {
                    free(workspace);
                    return ML_STATUS_INVALID_ARGUMENT;
                }
                ++split_counts[split_index];
            }
        }
        if (!manifest_pair_count(end - i, &group_pairs) ||
            audit->exact_duplicate_pairs > UINT64_MAX - group_pairs) {
            free(workspace);
            return ML_STATUS_INVALID_ARGUMENT;
        }
        audit->exact_duplicate_pairs += group_pairs;
        {
            size_t split_index;
            for (split_index = 0u; split_index < 3u; ++split_index) {
                uint64_t pairs;
                if (!manifest_pair_count(split_counts[split_index], &pairs) ||
                    same_split_pairs > UINT64_MAX - pairs) {
                    free(workspace);
                    return ML_STATUS_INVALID_ARGUMENT;
                }
                same_split_pairs += pairs;
            }
        }
        if (same_split_pairs > group_pairs ||
            audit->cross_split_duplicate_pairs >
                UINT64_MAX - (group_pairs - same_split_pairs)) {
            free(workspace);
            return ML_STATUS_INVALID_ARGUMENT;
        }
        audit->cross_split_duplicate_pairs += group_pairs - same_split_pairs;
        i = end;
    }
    free(workspace);
    return ML_STATUS_OK;
}

static ml_status manifest_collect_record_audit(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_manifest_audit* output,
    size_t* source_order) {
    manifest_index_entry* entries;
    ml_dataset_manifest_audit audit;
    ml_status status;
    size_t i;
    if (records == NULL || output == NULL || record_count == 0u ||
        record_count > SIZE_MAX / sizeof(*records) ||
        record_count > SIZE_MAX / sizeof(*entries)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    entries = (manifest_index_entry*)manifest_malloc(record_count * sizeof(*entries));
    if (entries == NULL) return ML_STATUS_ERROR;
    memset(&audit, 0, sizeof(audit));
    audit.record_count = (uint64_t)record_count;
    for (i = 0u; i < record_count; ++i) {
        size_t split_index;
        if (!ml_dataset_manifest_record_is_valid(&records[i])) {
            free(entries);
            return ML_STATUS_INVALID_ARGUMENT;
        }
        split_index = (size_t)records[i].split - 1u;
        if (split_index >= 3u || audit.split_records[split_index] == UINT64_MAX ||
            audit.split_bytes[split_index] > UINT64_MAX - records[i].byte_size) {
            free(entries);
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
        entries[i].source = records[i].source;
        entries[i].authorization = records[i].authorization;
        entries[i].sha256 = records[i].sha256;
        entries[i].byte_size = records[i].byte_size;
        entries[i].tokenizer = records[i].tokenizer;
        entries[i].filter_version = records[i].filter_version;
        entries[i].split = records[i].split;
    }
    status = manifest_audit_indexed(entries, record_count, &audit, source_order);
    free(entries);
    if (status != ML_STATUS_OK) return status;
    *output = audit;
    return ML_STATUS_OK;
}

static int manifest_audit_accepts(const ml_dataset_manifest_audit* audit) {
    return audit != NULL && audit->split_records[0] != 0u &&
           audit->split_records[1] != 0u && audit->split_records[2] != 0u &&
           audit->split_bytes[0] != 0u && audit->split_bytes[1] != 0u &&
           audit->split_bytes[2] != 0u && audit->exact_duplicate_pairs == 0u &&
           audit->duplicate_source_pairs == 0u &&
           audit->tokenizer_mismatch_records == 0u &&
           audit->filter_version_mismatch_records == 0u;
}

static void manifest_put_u32_le(uint8_t* output, uint32_t value) {
    output[0] = (uint8_t)value;
    output[1] = (uint8_t)(value >> 8u);
    output[2] = (uint8_t)(value >> 16u);
    output[3] = (uint8_t)(value >> 24u);
}

static void manifest_put_u64_le(uint8_t* output, uint64_t value) {
    size_t i;
    for (i = 0u; i < 8u; ++i) output[i] = (uint8_t)(value >> (i * 8u));
}

static uint32_t manifest_get_u32_le(const uint8_t* input) {
    return (uint32_t)input[0] | ((uint32_t)input[1] << 8u) |
           ((uint32_t)input[2] << 16u) | ((uint32_t)input[3] << 24u);
}

static uint64_t manifest_get_u64_le(const uint8_t* input) {
    uint64_t value = 0u;
    size_t i;
    for (i = 0u; i < 8u; ++i) value |= (uint64_t)input[i] << (i * 8u);
    return value;
}

static uint32_t manifest_crc32c(const uint8_t* data, size_t size) {
    uint32_t crc = UINT32_MAX;
    size_t i;
    for (i = 0u; i < size; ++i) {
        unsigned bit;
        crc ^= data[i];
        for (bit = 0u; bit < 8u; ++bit) {
            const uint32_t mask = (uint32_t)(0u - (crc & 1u));
            crc = (crc >> 1u) ^ (0x82f63b78u & mask);
        }
    }
    return crc ^ UINT32_MAX;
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

ml_status ml_dataset_manifest_record_serialize(
    const ml_dataset_manifest_record* record,
    uint8_t* output,
    size_t output_capacity,
    size_t* output_size) {
    uint8_t tokenizer[ML_TOKENIZER_SERIALIZED_SIZE];
    size_t tokenizer_size = 0u;
    size_t source_length;
    size_t authorization_length;
    uint32_t crc;
    if (record == NULL || output == NULL || output_size == NULL ||
        output_capacity < ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE ||
        !ml_dataset_manifest_record_is_valid(record) ||
        !manifest_bounded_string_length(record->source, sizeof(record->source),
                                        &source_length) ||
        !manifest_bounded_string_length(record->authorization,
                                        sizeof(record->authorization),
                                        &authorization_length) ||
        manifest_ranges_overlap(record, sizeof(*record), output,
                                output_capacity) ||
        manifest_ranges_overlap(record, sizeof(*record), output_size,
                                sizeof(*output_size)) ||
        manifest_ranges_overlap(output, output_capacity, output_size,
                                sizeof(*output_size)) ||
        ml_tokenizer_serialize(&record->tokenizer, tokenizer,
                               sizeof(tokenizer), &tokenizer_size) !=
            ML_STATUS_OK ||
        tokenizer_size != sizeof(tokenizer)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    memcpy(output, "TEZR", 4u);
    manifest_put_u32_le(output + 4u,
                        ML_DATASET_MANIFEST_RECORD_FORMAT_VERSION);
    manifest_put_u32_le(output + 8u, (uint32_t)source_length);
    manifest_put_u32_le(output + 12u, (uint32_t)authorization_length);
    memcpy(output + 16u, record->sha256, ML_SHA256_DIGEST_SIZE);
    manifest_put_u64_le(output + 48u, record->byte_size);
    memcpy(output + 56u, tokenizer, sizeof(tokenizer));
    manifest_put_u32_le(output + 96u, record->filter_version);
    manifest_put_u32_le(output + 100u, record->split);
    memcpy(output + 104u, record->source, sizeof(record->source));
    memcpy(output + 1128u, record->authorization,
           sizeof(record->authorization));
    crc = manifest_crc32c(output, 1384u);
    manifest_put_u32_le(output + 1384u, crc);
    *output_size = ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_record_deserialize(
    ml_dataset_manifest_record* output,
    const uint8_t* input,
    size_t input_size) {
    ml_dataset_manifest_record decoded;
    size_t source_length;
    size_t authorization_length;
    uint32_t encoded_source_length;
    uint32_t encoded_authorization_length;
    if (output == NULL || input == NULL ||
        input_size != ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE ||
        manifest_ranges_overlap(output, sizeof(*output), input, input_size) ||
        memcmp(input, "TEZR", 4u) != 0 ||
        manifest_get_u32_le(input + 4u) !=
            ML_DATASET_MANIFEST_RECORD_FORMAT_VERSION ||
        manifest_get_u32_le(input + 1384u) !=
            manifest_crc32c(input, 1384u)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    encoded_source_length = manifest_get_u32_le(input + 8u);
    encoded_authorization_length = manifest_get_u32_le(input + 12u);
    ml_dataset_manifest_record_set_empty(&decoded);
    memcpy(decoded.sha256, input + 16u, ML_SHA256_DIGEST_SIZE);
    decoded.byte_size = manifest_get_u64_le(input + 48u);
    if (ml_tokenizer_deserialize(&decoded.tokenizer, input + 56u,
                                 ML_TOKENIZER_SERIALIZED_SIZE) != ML_STATUS_OK) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    decoded.filter_version = manifest_get_u32_le(input + 96u);
    decoded.split = manifest_get_u32_le(input + 100u);
    memcpy(decoded.source, input + 104u, sizeof(decoded.source));
    memcpy(decoded.authorization, input + 1128u,
           sizeof(decoded.authorization));
    if (!ml_dataset_manifest_record_is_valid(&decoded) ||
        !manifest_bounded_string_length(decoded.source, sizeof(decoded.source),
                                        &source_length) ||
        !manifest_bounded_string_length(decoded.authorization,
                                        sizeof(decoded.authorization),
                                        &authorization_length) ||
        encoded_source_length != (uint32_t)source_length ||
        encoded_authorization_length != (uint32_t)authorization_length) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    *output = decoded;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_serialized_size(size_t record_count,
                                              size_t* output_size) {
    size_t size;
    if (output_size == NULL || record_count == 0u ||
        record_count >
            (SIZE_MAX - ML_DATASET_MANIFEST_HEADER_SIZE -
             ML_DATASET_MANIFEST_FOOTER_SIZE) /
                ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    size = ML_DATASET_MANIFEST_HEADER_SIZE +
           record_count * ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE +
           ML_DATASET_MANIFEST_FOOTER_SIZE;
    if ((uint64_t)size > UINT64_MAX / 8u) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    *output_size = size;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_serialize(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    uint8_t* output,
    size_t output_capacity,
    size_t* output_size) {
    ml_dataset_manifest_audit audit;
    uint8_t record_bytes[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    size_t* source_order;
    size_t required_size;
    size_t record_size;
    size_t position;
    size_t i;
    ml_status status;
    if (records == NULL || output == NULL || output_size == NULL ||
        ml_dataset_manifest_serialized_size(record_count, &required_size) !=
            ML_STATUS_OK ||
        output_capacity < required_size ||
        record_count > SIZE_MAX / sizeof(*records) ||
        manifest_ranges_overlap(records, record_count * sizeof(*records),
                                output, output_capacity) ||
        manifest_ranges_overlap(records, record_count * sizeof(*records),
                                output_size, sizeof(*output_size)) ||
        manifest_ranges_overlap(output, output_capacity, output_size,
                                sizeof(*output_size))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (record_count > SIZE_MAX / sizeof(*source_order)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    source_order = (size_t*)manifest_malloc(record_count * sizeof(*source_order));
    if (source_order == NULL) return ML_STATUS_ERROR;
    status = manifest_collect_record_audit(records, record_count, &audit,
                                           source_order);
    if (status != ML_STATUS_OK) {
        free(source_order);
        return status;
    }
    if (!manifest_audit_accepts(&audit)) {
        free(source_order);
        return ML_STATUS_INVALID_STATE;
    }
    for (i = 0u; i < record_count; ++i) {
        if (ml_dataset_manifest_record_serialize(
                &records[i], record_bytes, sizeof(record_bytes),
                &record_size) != ML_STATUS_OK ||
            record_size != sizeof(record_bytes)) {
            free(source_order);
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    memcpy(output, "TEZM", 4u);
    manifest_put_u32_le(output + 4u, ML_DATASET_MANIFEST_FORMAT_VERSION);
    manifest_put_u64_le(output + 8u, (uint64_t)record_count);
    manifest_put_u32_le(output + 16u,
                        ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE);
    manifest_put_u32_le(output + 20u, 0u);
    position = ML_DATASET_MANIFEST_HEADER_SIZE;
    for (i = 0u; i < record_count; ++i) {
        const size_t selected = source_order[i];
        if (ml_dataset_manifest_record_serialize(
                &records[selected], record_bytes, sizeof(record_bytes),
                &record_size) != ML_STATUS_OK ||
            record_size != sizeof(record_bytes)) {
            free(source_order);
            return ML_STATUS_INVALID_STATE;
        }
        memcpy(output + position, record_bytes, sizeof(record_bytes));
        position += sizeof(record_bytes);
    }
    if (ml_sha256_digest(output, position, digest) != ML_STATUS_OK) {
        free(source_order);
        return ML_STATUS_INVALID_STATE;
    }
    memcpy(output + position, digest, sizeof(digest));
    *output_size = required_size;
    free(source_order);
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_compute_identity(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    uint8_t output_digest[ML_SHA256_DIGEST_SIZE]) {
    ml_dataset_manifest_audit audit;
    ml_sha256_context sha;
    uint8_t header[ML_DATASET_MANIFEST_HEADER_SIZE];
    uint8_t record_bytes[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    uint8_t staged_digest[ML_SHA256_DIGEST_SIZE];
    size_t* source_order;
    size_t ignored_size;
    size_t record_size;
    size_t i;
    ml_status status;
    if (records == NULL || output_digest == NULL ||
        record_count > SIZE_MAX / sizeof(*records) ||
        ml_dataset_manifest_serialized_size(record_count, &ignored_size) !=
            ML_STATUS_OK ||
        manifest_ranges_overlap(records, record_count * sizeof(*records),
                                output_digest, ML_SHA256_DIGEST_SIZE)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (record_count > SIZE_MAX / sizeof(*source_order)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    source_order = (size_t*)manifest_malloc(record_count * sizeof(*source_order));
    if (source_order == NULL) return ML_STATUS_ERROR;
    status = manifest_collect_record_audit(records, record_count, &audit,
                                           source_order);
    if (status != ML_STATUS_OK) {
        free(source_order);
        return status;
    }
    if (!manifest_audit_accepts(&audit)) {
        free(source_order);
        return ML_STATUS_INVALID_STATE;
    }
    memcpy(header, "TEZM", 4u);
    manifest_put_u32_le(header + 4u, ML_DATASET_MANIFEST_FORMAT_VERSION);
    manifest_put_u64_le(header + 8u, (uint64_t)record_count);
    manifest_put_u32_le(header + 16u,
                        ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE);
    manifest_put_u32_le(header + 20u, 0u);
    if (ml_sha256_init(&sha) != ML_STATUS_OK ||
        ml_sha256_update(&sha, header, sizeof(header)) != ML_STATUS_OK) {
        free(source_order);
        return ML_STATUS_INVALID_STATE;
    }
    for (i = 0u; i < record_count; ++i) {
        const size_t selected = source_order[i];
        if (ml_dataset_manifest_record_serialize(
                &records[selected], record_bytes, sizeof(record_bytes),
                &record_size) != ML_STATUS_OK ||
            record_size != sizeof(record_bytes) ||
            ml_sha256_update(&sha, record_bytes, sizeof(record_bytes)) !=
                ML_STATUS_OK) {
            free(source_order);
            return ML_STATUS_INVALID_STATE;
        }
    }
    if (ml_sha256_final(&sha, staged_digest) != ML_STATUS_OK) {
        free(source_order);
        return ML_STATUS_INVALID_STATE;
    }
    memcpy(output_digest, staged_digest, sizeof(staged_digest));
    free(source_order);
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_deserialize(
    ml_dataset_manifest_record* output_records,
    size_t record_capacity,
    size_t* output_count,
    const uint8_t* input,
    size_t input_size) {
    ml_dataset_manifest_record current;
    manifest_index_entry* entries;
    ml_dataset_manifest_audit audit;
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    uint64_t encoded_count;
    size_t record_count;
    size_t required_size;
    size_t i;
    ml_status status;
    if (output_records == NULL || output_count == NULL || input == NULL ||
        input_size < ML_DATASET_MANIFEST_HEADER_SIZE +
                         ML_DATASET_MANIFEST_FOOTER_SIZE ||
        memcmp(input, "TEZM", 4u) != 0 ||
        manifest_get_u32_le(input + 4u) !=
            ML_DATASET_MANIFEST_FORMAT_VERSION ||
        manifest_get_u32_le(input + 16u) !=
            ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE ||
        manifest_get_u32_le(input + 20u) != 0u) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    encoded_count = manifest_get_u64_le(input + 8u);
    if (encoded_count == 0u || encoded_count > (uint64_t)SIZE_MAX) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    record_count = (size_t)encoded_count;
    if (record_count > record_capacity ||
        ml_dataset_manifest_serialized_size(record_count, &required_size) !=
            ML_STATUS_OK ||
        input_size != required_size ||
        record_capacity > SIZE_MAX / sizeof(*output_records) ||
        manifest_ranges_overlap(output_records,
                                record_capacity * sizeof(*output_records),
                                input, input_size) ||
        manifest_ranges_overlap(output_records,
                                record_capacity * sizeof(*output_records),
                                output_count, sizeof(*output_count)) ||
        manifest_ranges_overlap(input, input_size, output_count,
                                sizeof(*output_count)) ||
        ml_sha256_digest(input, input_size - ML_SHA256_DIGEST_SIZE,
                         digest) != ML_STATUS_OK ||
        memcmp(digest, input + input_size - ML_SHA256_DIGEST_SIZE,
               ML_SHA256_DIGEST_SIZE) != 0) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (record_count > SIZE_MAX / sizeof(*entries)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    entries = (manifest_index_entry*)manifest_malloc(record_count * sizeof(*entries));
    if (entries == NULL) return ML_STATUS_ERROR;
    memset(&audit, 0, sizeof(audit));
    audit.record_count = (uint64_t)record_count;
    for (i = 0u; i < record_count; ++i) {
        const uint8_t* encoded_record =
            input + ML_DATASET_MANIFEST_HEADER_SIZE +
            i * ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE;
        size_t split_index;
        if (ml_dataset_manifest_record_deserialize(
                &current, encoded_record,
                ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE) != ML_STATUS_OK ||
            (i > 0u && strcmp(entries[i - 1u].source, current.source) >= 0)) {
            free(entries);
            return ML_STATUS_INVALID_ARGUMENT;
        }
        split_index = (size_t)current.split - 1u;
        if (split_index >= 3u || audit.split_records[split_index] == UINT64_MAX ||
            audit.split_bytes[split_index] > UINT64_MAX - current.byte_size) {
            free(entries);
            return ML_STATUS_INVALID_ARGUMENT;
        }
        ++audit.split_records[split_index];
        audit.split_bytes[split_index] += current.byte_size;
        if (i > 0u &&
            !manifest_tokenizers_equal(&current.tokenizer,
                                       &entries[0].tokenizer)) {
            ++audit.tokenizer_mismatch_records;
        }
        if (i > 0u && current.filter_version != entries[0].filter_version) {
            ++audit.filter_version_mismatch_records;
        }
        entries[i].source = (const char*)(encoded_record + 104u);
        entries[i].authorization = (const char*)(encoded_record + 1128u);
        entries[i].sha256 = encoded_record + 16u;
        entries[i].byte_size = current.byte_size;
        entries[i].tokenizer = current.tokenizer;
        entries[i].filter_version = current.filter_version;
        entries[i].split = current.split;
    }
    status = manifest_audit_indexed(entries, record_count, &audit, NULL);
    if (status != ML_STATUS_OK) {
        free(entries);
        return status;
    }
    if (!manifest_audit_accepts(&audit)) {
        free(entries);
        return ML_STATUS_INVALID_STATE;
    }
    for (i = 0u; i < record_count; ++i) {
        ml_dataset_manifest_record_set_empty(&output_records[i]);
        memcpy(output_records[i].source, entries[i].source,
               sizeof(output_records[i].source));
        memcpy(output_records[i].authorization, entries[i].authorization,
               sizeof(output_records[i].authorization));
        memcpy(output_records[i].sha256, entries[i].sha256,
               sizeof(output_records[i].sha256));
        output_records[i].byte_size = entries[i].byte_size;
        output_records[i].tokenizer = entries[i].tokenizer;
        output_records[i].filter_version = entries[i].filter_version;
        output_records[i].split = entries[i].split;
    }
    *output_count = record_count;
    free(entries);
    return ML_STATUS_OK;
}

static FILE* manifest_open_temporary(const char* path,
                                     size_t path_length,
                                     char** output_path) {
    char* temporary;
    unsigned int attempt;
    if (path == NULL || output_path == NULL || path_length > SIZE_MAX - 32u) {
        return NULL;
    }
    temporary = (char*)manifest_malloc(path_length + 32u);
    if (temporary == NULL) return NULL;
    if (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_OPEN)) {
        free(temporary);
        return NULL;
    }
    for (attempt = 0u; attempt < 1000u; ++attempt) {
        FILE* file;
        const int length = snprintf(temporary, path_length + 32u,
                                    "%s.tmp.%u", path, attempt);
        if (length < 0 || (size_t)length >= path_length + 32u) {
            free(temporary);
            return NULL;
        }
#ifdef _WIN32
        {
            HANDLE handle = CreateFileA(temporary, GENERIC_WRITE, 0, NULL,
                                        CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
            int descriptor;
            if (handle == INVALID_HANDLE_VALUE) {
                if (GetLastError() == ERROR_FILE_EXISTS ||
                    GetLastError() == ERROR_ALREADY_EXISTS) {
                    continue;
                }
                free(temporary);
                return NULL;
            }
            descriptor = _open_osfhandle((intptr_t)handle,
                                         _O_BINARY | _O_WRONLY);
            if (descriptor < 0) {
                (void)CloseHandle(handle);
                (void)remove(temporary);
                free(temporary);
                return NULL;
            }
            file = _fdopen(descriptor, "wb");
            if (file == NULL) {
                (void)_close(descriptor);
                (void)remove(temporary);
                free(temporary);
                return NULL;
            }
        }
#else
        errno = 0;
        file = fopen(temporary, "wbx");
        if (file == NULL && errno == EEXIST) continue;
        if (file == NULL) {
            free(temporary);
            return NULL;
        }
#endif
        *output_path = temporary;
        return file;
    }
    free(temporary);
    return NULL;
}

static int manifest_sync_file(FILE* file) {
    if (file == NULL ||
        manifest_should_fail(ML_DATASET_MANIFEST_FAULT_SYNC)) {
        return 0;
    }
#ifdef _WIN32
    {
        const intptr_t handle = _get_osfhandle(_fileno(file));
        return handle != -1 && FlushFileBuffers((HANDLE)handle) != 0;
    }
#else
    return fsync(fileno(file)) == 0;
#endif
}

static int manifest_replace_file(char* temporary, const char* destination) {
    if (temporary == NULL || destination == NULL) return 0;
#ifdef _WIN32
    {
        unsigned int attempt;
        if (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_REPLACE)) return 0;
        for (attempt = 0u; attempt < 16u; ++attempt) {
            DWORD error;
            if (MoveFileExA(temporary, destination,
                            MOVEFILE_REPLACE_EXISTING |
                                MOVEFILE_WRITE_THROUGH)) {
                (void)manifest_should_fail(
                    ML_DATASET_MANIFEST_FAULT_AFTER_REPLACE);
                return 1;
            }
            error = GetLastError();
            if ((error != ERROR_ACCESS_DENIED &&
                 error != ERROR_SHARING_VIOLATION) ||
                attempt == 15u) {
                return 0;
            }
            Sleep(1u);
        }
        return 0;
    }
#else
    {
        char* slash = strrchr(temporary, '/');
        int directory;
        if (slash == NULL) {
            directory = open(".", O_RDONLY);
        } else if (slash == temporary) {
            directory = open("/", O_RDONLY);
        } else {
            const char saved = *slash;
            *slash = '\0';
            directory = open(temporary, O_RDONLY);
            *slash = saved;
        }
        if (directory < 0) return 0;
        if (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_REPLACE) ||
            rename(temporary, destination) != 0) {
            (void)close(directory);
            return 0;
        }
        (void)manifest_should_fail(ML_DATASET_MANIFEST_FAULT_AFTER_REPLACE);
        if (!manifest_should_fail(
                ML_DATASET_MANIFEST_FAULT_DIRECTORY_SYNC)) {
            (void)fsync(directory);
        }
        (void)close(directory);
        (void)manifest_should_fail(ML_DATASET_MANIFEST_FAULT_DIRECTORY_CLOSE);
        return 1;
    }
#endif
}

static int manifest_cleanup_temporary(const char* temporary) {
    int removed;
    int injected;
    errno = 0;
    removed = remove(temporary) == 0 || errno == ENOENT;
    injected = manifest_should_fail(ML_DATASET_MANIFEST_FAULT_CLEANUP);
    return removed && !injected;
}

static ml_status manifest_atomic_write(const char* path,
                                       size_t path_length,
                                       const uint8_t* data,
                                       size_t size) {
    char* temporary = NULL;
    FILE* file = manifest_open_temporary(path, path_length, &temporary);
    int ok;
    int cleanup_ok = 1;
    if (file == NULL) {
        return g_manifest_fault.fault == ML_DATASET_MANIFEST_FAULT_ALLOCATE
                   ? ML_STATUS_ERROR
                   : ML_STATUS_IO_ERROR;
    }

    if (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_WRITE)) {
        const size_t short_size = size > 0u ? size - 1u : 0u;
        ok = fwrite(data, 1u, short_size, file) == size;
    } else {
        ok = fwrite(data, 1u, size, file) == size;
    }
    if (ok && (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_FLUSH) ||
               fflush(file) != 0)) {
        ok = 0;
    }
    if (ok && !manifest_sync_file(file)) ok = 0;
    if (fclose(file) != 0 ||
        manifest_should_fail(ML_DATASET_MANIFEST_FAULT_CLOSE)) {
        ok = 0;
    }
    if (ok && manifest_cleanup_fault_pending()) ok = 0;
    if (ok) ok = manifest_replace_file(temporary, path);
    if (!ok) cleanup_ok = manifest_cleanup_temporary(temporary);
    free(temporary);
    return ok && cleanup_ok ? ML_STATUS_OK : ML_STATUS_IO_ERROR;
}

ml_status ml_dataset_manifest_save_file(
    const char* path,
    const ml_dataset_manifest_record* records,
    size_t record_count) {
    ml_dataset_manifest_audit audit;
    uint8_t* encoded;
    size_t path_length;
    size_t encoded_size;
    size_t produced_size = 0u;
    ml_status status;
    if (!manifest_path_length(path, &path_length) || records == NULL ||
        record_count == 0u ||
        record_count > ML_DATASET_MANIFEST_MAX_RECORDS ||
        record_count > SIZE_MAX / sizeof(*records) ||
        ml_dataset_manifest_serialized_size(record_count, &encoded_size) !=
            ML_STATUS_OK ||
        encoded_size > ML_DATASET_MANIFEST_MAX_FILE_BYTES) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = ml_dataset_manifest_validate(records, record_count, &audit);
    if (status != ML_STATUS_OK) return status;
    encoded = (uint8_t*)manifest_malloc(encoded_size);
    if (encoded == NULL) return ML_STATUS_ERROR;
    status = ml_dataset_manifest_serialize(records, record_count, encoded,
                                           encoded_size, &produced_size);
    if (status == ML_STATUS_OK && produced_size != encoded_size) {
        status = ML_STATUS_INVALID_STATE;
    }
    if (status == ML_STATUS_OK) {
        status = manifest_atomic_write(path, path_length, encoded, encoded_size);
    }
    free(encoded);
    return status;
}

static ml_status manifest_read_file(const char* path,
                                    uint8_t** output_data,
                                    size_t* output_size) {
    FILE* file;
    long file_length = -1L;
    uint8_t* data = NULL;
    ml_status status = ML_STATUS_OK;
    int close_failed;
    if (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_OPEN)) {
        return ML_STATUS_IO_ERROR;
    }
    file = fopen(path, "rb");
    if (file == NULL) return ML_STATUS_IO_ERROR;
    if (fseek(file, 0L, SEEK_END) != 0 ||
        (file_length = ftell(file)) < 0L ||
        (uint64_t)file_length > ML_DATASET_MANIFEST_MAX_FILE_BYTES ||
        (size_t)file_length < ML_DATASET_MANIFEST_HEADER_SIZE +
                                  ML_DATASET_MANIFEST_FOOTER_SIZE ||
        fseek(file, 0L, SEEK_SET) != 0) {
        status = ML_STATUS_INVALID_STATE;
    }
    if (status == ML_STATUS_OK) {
        data = (uint8_t*)manifest_malloc((size_t)file_length);
        if (data == NULL) status = ML_STATUS_ERROR;
    }
    if (status == ML_STATUS_OK) {
        size_t read_size;
        if (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_READ)) {
            const size_t short_size = (size_t)file_length - 1u;
            read_size = fread(data, 1u, short_size, file);
        } else {
            read_size = fread(data, 1u, (size_t)file_length, file);
        }
        if (read_size != (size_t)file_length || ferror(file)) {
            status = ML_STATUS_IO_ERROR;
        } else {
            const int trailing = fgetc(file);
            if (ferror(file)) {
                status = ML_STATUS_IO_ERROR;
            } else if (trailing != EOF) {
                status = ML_STATUS_INVALID_STATE;
            }
        }
    }
    close_failed = fclose(file) != 0;
    if (manifest_should_fail(ML_DATASET_MANIFEST_FAULT_CLOSE)) close_failed = 1;
    if (close_failed) status = ML_STATUS_IO_ERROR;
    if (status != ML_STATUS_OK) {
        free(data);
        return status;
    }
    *output_data = data;
    *output_size = (size_t)file_length;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_load_file(
    const char* path,
    ml_dataset_manifest_record* output_records,
    size_t record_capacity,
    size_t* output_count) {
    uint8_t* encoded = NULL;
    size_t encoded_size = 0u;
    size_t path_length;
    ml_status status;
    if (!manifest_path_length(path, &path_length) || output_records == NULL ||
        output_count == NULL || record_capacity == 0u ||
        record_capacity > ML_DATASET_MANIFEST_MAX_RECORDS ||
        record_capacity > SIZE_MAX / sizeof(*output_records) ||
        manifest_ranges_overlap(path, path_length + 1u, output_records,
                                record_capacity * sizeof(*output_records)) ||
        manifest_ranges_overlap(path, path_length + 1u, output_count,
                                sizeof(*output_count)) ||
        manifest_ranges_overlap(output_records,
                                record_capacity * sizeof(*output_records),
                                output_count, sizeof(*output_count))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = manifest_read_file(path, &encoded, &encoded_size);
    if (status != ML_STATUS_OK) return status;
    if (encoded_size < ML_DATASET_MANIFEST_HEADER_SIZE +
                           ML_DATASET_MANIFEST_FOOTER_SIZE ||
        memcmp(encoded, "TEZM", 4u) != 0 ||
        manifest_get_u32_le(encoded + 4u) !=
            ML_DATASET_MANIFEST_FORMAT_VERSION ||
        manifest_get_u64_le(encoded + 8u) == 0u ||
        manifest_get_u64_le(encoded + 8u) > (uint64_t)record_capacity) {
        status = manifest_get_u64_le(encoded + 8u) >
                         (uint64_t)record_capacity
                     ? ML_STATUS_INVALID_ARGUMENT
                     : ML_STATUS_INVALID_STATE;
    } else {
        status = ml_dataset_manifest_deserialize(
            output_records, record_capacity, output_count, encoded,
            encoded_size);
        if (status != ML_STATUS_OK && status != ML_STATUS_ERROR) {
            status = ML_STATUS_INVALID_STATE;
        }
    }
    free(encoded);
    return status;
}

ml_status ml_dataset_manifest_load_alloc(
    const char* path,
    ml_dataset_manifest_record** output_records,
    size_t* output_count) {
    uint8_t* encoded = NULL;
    ml_dataset_manifest_record* staged = NULL;
    size_t encoded_size = 0u;
    size_t path_length;
    size_t record_count;
    size_t decoded_count = 0u;
    uint64_t encoded_count;
    ml_status status;
    if (!manifest_path_length(path, &path_length) || output_records == NULL ||
        output_count == NULL || *output_records != NULL || *output_count != 0u ||
        manifest_ranges_overlap(path, path_length + 1u, output_records,
                                sizeof(*output_records)) ||
        manifest_ranges_overlap(path, path_length + 1u, output_count,
                                sizeof(*output_count)) ||
        manifest_ranges_overlap(output_records, sizeof(*output_records),
                                output_count, sizeof(*output_count))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = manifest_read_file(path, &encoded, &encoded_size);
    if (status != ML_STATUS_OK) return status;
    if (encoded_size < ML_DATASET_MANIFEST_HEADER_SIZE +
                           ML_DATASET_MANIFEST_FOOTER_SIZE ||
        memcmp(encoded, "TEZM", 4u) != 0 ||
        manifest_get_u32_le(encoded + 4u) !=
            ML_DATASET_MANIFEST_FORMAT_VERSION) {
        status = ML_STATUS_INVALID_STATE;
        goto done;
    }
    encoded_count = manifest_get_u64_le(encoded + 8u);
    if (encoded_count == 0u ||
        encoded_count > (uint64_t)ML_DATASET_MANIFEST_MAX_RECORDS ||
        encoded_count > (uint64_t)(SIZE_MAX / sizeof(*staged))) {
        status = ML_STATUS_INVALID_STATE;
        goto done;
    }
    record_count = (size_t)encoded_count;
    staged = (ml_dataset_manifest_record*)manifest_malloc(
        record_count * sizeof(*staged));
    if (staged == NULL) {
        status = ML_STATUS_ERROR;
        goto done;
    }
    status = ml_dataset_manifest_deserialize(staged, record_count,
                                             &decoded_count, encoded,
                                             encoded_size);
    if (status != ML_STATUS_OK || decoded_count != record_count) {
        if (status != ML_STATUS_ERROR) status = ML_STATUS_INVALID_STATE;
        goto done;
    }
    *output_records = staged;
    *output_count = decoded_count;
    staged = NULL;
    status = ML_STATUS_OK;

done:
    free(staged);
    free(encoded);
    return status;
}

void ml_dataset_manifest_records_free(ml_dataset_manifest_record* records) {
    free(records);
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
    ml_status status;
    if (records == NULL || output == NULL || record_count == 0u ||
        record_count > SIZE_MAX / sizeof(*records) ||
        manifest_ranges_overlap(records, record_count * sizeof(*records),
                                output, sizeof(*output))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = manifest_collect_record_audit(records, record_count, &audit, NULL);
    if (status != ML_STATUS_OK) return status;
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
    if (!manifest_audit_accepts(&audit)) {
        return ML_STATUS_INVALID_STATE;
    }
    return ML_STATUS_OK;
}
