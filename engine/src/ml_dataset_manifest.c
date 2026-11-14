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
    const char* previous_source = NULL;
    size_t required_size;
    size_t record_size;
    size_t position;
    size_t i;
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
    if (ml_dataset_manifest_validate(records, record_count, &audit) !=
        ML_STATUS_OK) {
        return ML_STATUS_INVALID_STATE;
    }
    for (i = 0u; i < record_count; ++i) {
        if (ml_dataset_manifest_record_serialize(
                &records[i], record_bytes, sizeof(record_bytes),
                &record_size) != ML_STATUS_OK ||
            record_size != sizeof(record_bytes)) {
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
        size_t selected = SIZE_MAX;
        size_t j;
        for (j = 0u; j < record_count; ++j) {
            if ((previous_source == NULL ||
                 strcmp(records[j].source, previous_source) > 0) &&
                (selected == SIZE_MAX ||
                 strcmp(records[j].source, records[selected].source) < 0)) {
                selected = j;
            }
        }
        if (selected == SIZE_MAX ||
            ml_dataset_manifest_record_serialize(
                &records[selected], record_bytes, sizeof(record_bytes),
                &record_size) != ML_STATUS_OK ||
            record_size != sizeof(record_bytes)) {
            return ML_STATUS_INVALID_STATE;
        }
        memcpy(output + position, record_bytes, sizeof(record_bytes));
        position += sizeof(record_bytes);
        previous_source = records[selected].source;
    }
    if (ml_sha256_digest(output, position, digest) != ML_STATUS_OK) {
        return ML_STATUS_INVALID_STATE;
    }
    memcpy(output + position, digest, sizeof(digest));
    *output_size = required_size;
    return ML_STATUS_OK;
}

ml_status ml_dataset_manifest_deserialize(
    ml_dataset_manifest_record* output_records,
    size_t record_capacity,
    size_t* output_count,
    const uint8_t* input,
    size_t input_size) {
    ml_dataset_manifest_record current;
    ml_dataset_manifest_record previous;
    ml_dataset_manifest_record earlier;
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    uint64_t encoded_count;
    size_t record_count;
    size_t required_size;
    uint64_t split_records[3] = {0u, 0u, 0u};
    uint64_t split_bytes[3] = {0u, 0u, 0u};
    size_t i;
    int have_previous = 0;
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

    for (i = 0u; i < record_count; ++i) {
        const uint8_t* encoded_record =
            input + ML_DATASET_MANIFEST_HEADER_SIZE +
            i * ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE;
        const size_t split_index =
            manifest_get_u32_le(encoded_record + 100u) - 1u;
        size_t j;
        if (ml_dataset_manifest_record_deserialize(
                &current, encoded_record,
                ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE) != ML_STATUS_OK ||
            (have_previous && strcmp(previous.source, current.source) >= 0) ||
            split_index >= 3u || split_records[split_index] == UINT64_MAX ||
            split_bytes[split_index] > UINT64_MAX - current.byte_size) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        if (have_previous &&
            (!manifest_tokenizers_equal(&previous.tokenizer,
                                        &current.tokenizer) ||
             previous.filter_version != current.filter_version)) {
            return ML_STATUS_INVALID_STATE;
        }
        for (j = 0u; j < i; ++j) {
            const uint8_t* earlier_bytes =
                input + ML_DATASET_MANIFEST_HEADER_SIZE +
                j * ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE;
            if (ml_dataset_manifest_record_deserialize(
                    &earlier, earlier_bytes,
                    ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE) != ML_STATUS_OK) {
                return ML_STATUS_INVALID_ARGUMENT;
            }
            if (earlier.byte_size == current.byte_size &&
                memcmp(earlier.sha256, current.sha256,
                       ML_SHA256_DIGEST_SIZE) == 0) {
                return ML_STATUS_INVALID_STATE;
            }
        }
        ++split_records[split_index];
        split_bytes[split_index] += current.byte_size;
        previous = current;
        have_previous = 1;
    }
    for (i = 0u; i < 3u; ++i) {
        if (split_records[i] == 0u || split_bytes[i] == 0u) {
            return ML_STATUS_INVALID_STATE;
        }
    }
    for (i = 0u; i < record_count; ++i) {
        const uint8_t* encoded_record =
            input + ML_DATASET_MANIFEST_HEADER_SIZE +
            i * ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE;
        if (ml_dataset_manifest_record_deserialize(
                &output_records[i], encoded_record,
                ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE) != ML_STATUS_OK) {
            return ML_STATUS_INVALID_STATE;
        }
    }
    *output_count = record_count;
    return ML_STATUS_OK;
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
