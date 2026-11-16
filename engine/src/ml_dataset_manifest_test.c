#include "ml_dataset_manifest_test.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ml_dataset_manifest.h"

#define MANIFEST_TEST_CONTAINER_SIZE \
    (ML_DATASET_MANIFEST_HEADER_SIZE + \
     3u * ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE + \
     ML_DATASET_MANIFEST_FOOTER_SIZE)

static int manifest_record_is_empty(const ml_dataset_manifest_record* record) {
    ml_dataset_manifest_record empty;
    ml_dataset_manifest_record_set_empty(&empty);
    return record != NULL && memcmp(record, &empty, sizeof(empty)) == 0;
}

static uint32_t manifest_test_get_u32_le(const uint8_t* input) {
    return (uint32_t)input[0] | ((uint32_t)input[1] << 8u) |
           ((uint32_t)input[2] << 16u) | ((uint32_t)input[3] << 24u);
}

static ml_status manifest_test_write_file(const char* path,
                                          const uint8_t* data,
                                          size_t size) {
    FILE* file = fopen(path, "wb");
    int ok;
    if (file == NULL) return ML_STATUS_IO_ERROR;
    ok = fwrite(data, 1u, size, file) == size;
    if (fclose(file) != 0) ok = 0;
    return ok ? ML_STATUS_OK : ML_STATUS_IO_ERROR;
}

static ml_status manifest_test_read_file(const char* path,
                                         uint8_t* data,
                                         size_t capacity,
                                         size_t* output_size) {
    FILE* file;
    size_t size;
    int extra;
    int ok;
    if (path == NULL || data == NULL || output_size == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    file = fopen(path, "rb");
    if (file == NULL) return ML_STATUS_IO_ERROR;
    size = fread(data, 1u, capacity, file);
    extra = fgetc(file);
    ok = !ferror(file) && extra == EOF;
    if (fclose(file) != 0) ok = 0;
    if (!ok) return ML_STATUS_IO_ERROR;
    *output_size = size;
    return ML_STATUS_OK;
}

static int manifest_test_file_absent(const char* path) {
    FILE* file = fopen(path, "rb");
    if (file == NULL) return 1;
    (void)fclose(file);
    return 0;
}

static ml_status manifest_test_make_records(
    ml_dataset_manifest_record records[3]) {
    static const uint8_t train_data[] = { 't', 'r', 'a', 'i', 'n' };
    static const uint8_t validation_data[] = { 'v', 'a', 'l' };
    static const uint8_t test_data[] = { 't', 'e', 's', 't' };
    ml_tokenizer tokenizer;
    if (records == NULL ||
        ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[0], "z://train", "owner-authorized", train_data,
            sizeof(train_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[1], "a://validation", "owner-authorized",
            validation_data, sizeof(validation_data), &tokenizer,
            ML_DATASET_FILTER_VERSION, ML_DATASET_SPLIT_VALIDATION) !=
            ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[2], "m://test", "owner-authorized", test_data,
            sizeof(test_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TEST) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status manifest_test_record_construction(void) {
    static const uint8_t abc[] = { 'a', 'b', 'c' };
    static const uint8_t abc_digest[ML_SHA256_DIGEST_SIZE] = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
        0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
        0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
    };
    const char* path = "ml_manifest_record_test.bin";
    ml_tokenizer tokenizer;
    ml_dataset_manifest_record from_bytes;
    ml_dataset_manifest_record repeated;
    ml_dataset_manifest_record from_file;
    FILE* file;
    ml_status result = ML_STATUS_ERROR;
    ml_dataset_manifest_record_set_empty(&from_bytes);
    ml_dataset_manifest_record_set_empty(&repeated);
    ml_dataset_manifest_record_set_empty(&from_file);
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &from_bytes, "memory://abc", "CC0-1.0", abc, sizeof(abc),
            &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &repeated, "memory://abc", "CC0-1.0", abc, sizeof(abc),
            &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK ||
        !ml_dataset_manifest_record_is_valid(&from_bytes) ||
        memcmp(&from_bytes, &repeated, sizeof(from_bytes)) != 0 ||
        from_bytes.byte_size != 3u ||
        memcmp(from_bytes.sha256, abc_digest, sizeof(abc_digest)) != 0) {
        return ML_STATUS_ERROR;
    }
    file = fopen(path, "wb");
    if (file == NULL) return ML_STATUS_ERROR;
    if (fwrite(abc, 1u, sizeof(abc), file) != sizeof(abc)) {
        (void)fclose(file);
        (void)remove(path);
        return ML_STATUS_ERROR;
    }
    if (fclose(file) != 0) {
        (void)remove(path);
        return ML_STATUS_ERROR;
    }
    if (ml_dataset_manifest_record_from_file(
            &from_file, path, "owner-authorized", &tokenizer,
            ML_DATASET_FILTER_VERSION, ML_DATASET_SPLIT_VALIDATION) !=
            ML_STATUS_OK ||
        from_file.byte_size != 3u ||
        memcmp(from_file.sha256, abc_digest, sizeof(abc_digest)) != 0) {
        goto done;
    }
    result = ML_STATUS_OK;
done:
    (void)remove(path);
    return result;
}

static ml_status manifest_test_rejects_invalid_transactionally(void) {
    static const uint8_t content[] = { 1u, 2u, 3u };
    ml_tokenizer tokenizer;
    ml_dataset_manifest_record record;
    ml_dataset_manifest_record before;
    char long_source[ML_DATASET_SOURCE_MAX + 1u];
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK) return ML_STATUS_ERROR;
    memset(&record, 0xA5, sizeof(record));
    before = record;
    memset(long_source, 'a', sizeof(long_source));
    long_source[sizeof(long_source) - 1u] = '\0';
    if (ml_dataset_manifest_record_from_bytes(
            &record, "memory://invalid", "", content, sizeof(content),
            &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&record, &before, sizeof(record)) != 0 ||
        ml_dataset_manifest_record_from_bytes(
            &record, long_source, "authorized", content, sizeof(content),
            &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&record, &before, sizeof(record)) != 0 ||
        ml_dataset_manifest_record_from_bytes(
            &record, "memory://invalid", "authorized", content,
            sizeof(content), &tokenizer, 0u,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&record, &before, sizeof(record)) != 0) {
        return ML_STATUS_ERROR;
    }
    ml_dataset_manifest_record_set_empty(&record);
    if (!manifest_record_is_empty(&record)) return ML_STATUS_ERROR;
    memcpy(record.source, "alias", 6u);
    before = record;
    if (ml_dataset_manifest_record_from_bytes(
            &record, record.source, "authorized", content, sizeof(content),
            &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&record, &before, sizeof(record)) != 0) {
        return ML_STATUS_ERROR;
    }
    if (ml_dataset_manifest_record_from_bytes(
            &record, "memory://canonical", "authorized", content,
            sizeof(content), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    record.source[ML_DATASET_SOURCE_MAX - 1u] = 'x';
    if (ml_dataset_manifest_record_is_valid(&record)) return ML_STATUS_ERROR;
    return ML_STATUS_OK;
}

static ml_status manifest_test_record_codec(void) {
    typedef union {
        ml_dataset_manifest_record record;
        uint8_t bytes[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    } manifest_test_record_alias;
    static const uint8_t content[] = { 'a', 'b', 'c' };
    static const size_t corrupt_offsets[] = {
        0u, 4u, 8u, 16u, 48u, 56u, 96u, 100u, 104u, 1128u, 1384u
    };
    ml_tokenizer tokenizer;
    ml_dataset_manifest_record record;
    ml_dataset_manifest_record decoded;
    ml_dataset_manifest_record before;
    uint8_t encoded[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    uint8_t repeated[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    uint8_t corrupt[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    uint8_t unchanged[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    size_t encoded_size = 0u;
    size_t repeated_size = 0u;
    size_t i = 0u;
    manifest_test_record_alias alias;
    manifest_test_record_alias alias_before;

    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &record, "memory://abc", "CC0-1.0", content, sizeof(content),
            &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK ||
        ml_dataset_manifest_record_serialize(
            &record, encoded, sizeof(encoded), &encoded_size) != ML_STATUS_OK ||
        ml_dataset_manifest_record_serialize(
            &record, repeated, sizeof(repeated), &repeated_size) != ML_STATUS_OK ||
        encoded_size != sizeof(encoded) || repeated_size != sizeof(repeated) ||
        memcmp(encoded, repeated, sizeof(encoded)) != 0 ||
        memcmp(encoded, "TEZR", 4u) != 0 ||
        manifest_test_get_u32_le(encoded + 4u) !=
            ML_DATASET_MANIFEST_RECORD_FORMAT_VERSION ||
        manifest_test_get_u32_le(encoded + 8u) != 12u ||
        manifest_test_get_u32_le(encoded + 12u) != 7u ||
        memcmp(encoded + 104u, "memory://abc", 13u) != 0 ||
        memcmp(encoded + 1128u, "CC0-1.0", 8u) != 0 ||
        ml_dataset_manifest_record_deserialize(
            &decoded, encoded, sizeof(encoded)) != ML_STATUS_OK ||
        memcmp(&decoded, &record, sizeof(record)) != 0) {
        return ML_STATUS_ERROR;
    }

    memset(unchanged, 0xa5, sizeof(unchanged));
    memcpy(repeated, unchanged, sizeof(repeated));
    repeated_size = 777u;
    if (ml_dataset_manifest_record_serialize(
            &record, repeated, sizeof(repeated) - 1u, &repeated_size) !=
            ML_STATUS_INVALID_ARGUMENT ||
        repeated_size != 777u ||
        memcmp(repeated, unchanged, sizeof(repeated)) != 0) {
        return ML_STATUS_ERROR;
    }

    memset(&alias, 0, sizeof(alias));
    alias.record = record;
    alias_before = alias;
    repeated_size = 777u;
    if (ml_dataset_manifest_record_serialize(
            &alias.record, alias.bytes, sizeof(alias.bytes), &repeated_size) !=
            ML_STATUS_INVALID_ARGUMENT ||
        repeated_size != 777u ||
        memcmp(&alias, &alias_before, sizeof(alias)) != 0) {
        return ML_STATUS_ERROR;
    }
    memcpy(alias.bytes, encoded, sizeof(encoded));
    alias_before = alias;
    if (ml_dataset_manifest_record_deserialize(
            &alias.record, alias.bytes, sizeof(alias.bytes)) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&alias, &alias_before, sizeof(alias)) != 0) {
        return ML_STATUS_ERROR;
    }

    for (i = 0u; i < sizeof(corrupt_offsets) / sizeof(corrupt_offsets[0]); ++i) {
        memcpy(corrupt, encoded, sizeof(corrupt));
        corrupt[corrupt_offsets[i]] ^= 1u;
        memset(&decoded, 0xa5, sizeof(decoded));
        before = decoded;
        if (ml_dataset_manifest_record_deserialize(
                &decoded, corrupt, sizeof(corrupt)) !=
                ML_STATUS_INVALID_ARGUMENT ||
            memcmp(&decoded, &before, sizeof(decoded)) != 0) {
            return ML_STATUS_ERROR;
        }
    }

    memset(&decoded, 0xa5, sizeof(decoded));
    before = decoded;
    if (ml_dataset_manifest_record_deserialize(
            &decoded, encoded, sizeof(encoded) - 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&decoded, &before, sizeof(decoded)) != 0 ||
        ml_dataset_manifest_record_deserialize(
            &decoded, encoded, sizeof(encoded) + 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&decoded, &before, sizeof(decoded)) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status manifest_test_audit_and_contamination(void) {
    static const uint8_t train_data[] = { 't', 'r', 'a', 'i', 'n' };
    static const uint8_t validation_data[] = { 'v', 'a', 'l' };
    static const uint8_t test_data[] = { 't', 'e', 's', 't' };
    ml_tokenizer tokenizer;
    ml_dataset_manifest_record records[3];
    ml_dataset_manifest_record duplicate_group[3];
    ml_dataset_manifest_audit audit;
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[0], "memory://train", "authorized", train_data,
            sizeof(train_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[1], "memory://validation", "authorized", validation_data,
            sizeof(validation_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_VALIDATION) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[2], "memory://test", "authorized", test_data,
            sizeof(test_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TEST) != ML_STATUS_OK ||
        ml_dataset_manifest_validate(records, 3u, &audit) != ML_STATUS_OK ||
        audit.record_count != 3u || audit.split_records[0] != 1u ||
        audit.split_records[1] != 1u || audit.split_records[2] != 1u ||
        audit.split_bytes[0] != sizeof(train_data) ||
        audit.split_bytes[1] != sizeof(validation_data) ||
        audit.split_bytes[2] != sizeof(test_data) ||
        audit.exact_duplicate_pairs != 0u ||
        audit.cross_split_duplicate_pairs != 0u ||
        audit.duplicate_source_pairs != 0u ||
        audit.tokenizer_mismatch_records != 0u ||
        audit.filter_version_mismatch_records != 0u) {
        return ML_STATUS_ERROR;
    }
    if (ml_dataset_manifest_record_from_bytes(
            &records[2], "memory://test-copy", "authorized", train_data,
            sizeof(train_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TEST) != ML_STATUS_OK ||
        ml_dataset_manifest_validate(records, 3u, &audit) !=
            ML_STATUS_INVALID_STATE ||
        audit.exact_duplicate_pairs != 1u ||
        audit.cross_split_duplicate_pairs != 1u) {
        return ML_STATUS_ERROR;
    }
    memcpy(duplicate_group, records, sizeof(duplicate_group));
    duplicate_group[1].byte_size = duplicate_group[0].byte_size;
    duplicate_group[2].byte_size = duplicate_group[0].byte_size;
    memcpy(duplicate_group[1].sha256, duplicate_group[0].sha256,
           ML_SHA256_DIGEST_SIZE);
    memcpy(duplicate_group[2].sha256, duplicate_group[0].sha256,
           ML_SHA256_DIGEST_SIZE);
    if (ml_dataset_manifest_audit_records(duplicate_group, 3u, &audit) !=
            ML_STATUS_OK ||
        audit.exact_duplicate_pairs != 3u ||
        audit.cross_split_duplicate_pairs != 3u) {
        return ML_STATUS_ERROR;
    }
    if (ml_dataset_manifest_record_from_bytes(
            &records[2], "memory://test", "authorized", test_data,
            sizeof(test_data), &tokenizer, ML_DATASET_FILTER_VERSION + 1u,
            ML_DATASET_SPLIT_TEST) != ML_STATUS_OK ||
        ml_dataset_manifest_validate(records, 3u, &audit) !=
            ML_STATUS_INVALID_STATE ||
        audit.filter_version_mismatch_records != 1u) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status manifest_test_audit_failure_preserves_output(void) {
    static const uint8_t a[] = { 'a' };
    static const uint8_t b[] = { 'b' };
    ml_tokenizer tokenizer;
    ml_dataset_manifest_record records[2];
    ml_dataset_manifest_audit audit;
    ml_dataset_manifest_audit before;
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[0], "memory://a", "authorized", a, sizeof(a),
            &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[1], "memory://b", "authorized", b, sizeof(b),
            &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    records[0].byte_size = UINT64_MAX;
    records[1].byte_size = 1u;
    memset(&audit, 0xA5, sizeof(audit));
    before = audit;
    if (ml_dataset_manifest_audit_records(records, 2u, &audit) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&audit, &before, sizeof(audit)) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static size_t manifest_test_ceil_log2(size_t value) {
    size_t result = 0u;
    size_t power = 1u;
    while (power < value) {
        if (power > SIZE_MAX / 2u) return SIZE_MAX;
        power *= 2u;
        ++result;
    }
    return result;
}

static ml_status manifest_test_indexed_scale_and_failures(void) {
    const size_t count = ML_DATASET_MANIFEST_MAX_RECORDS;
    ml_dataset_manifest_record* records;
    ml_dataset_manifest_audit audit;
    ml_dataset_manifest_audit before;
    ml_tokenizer tokenizer;
    size_t comparisons;
    size_t comparison_bound;
    size_t i;
    ml_status result = ML_STATUS_ERROR;
    if (count < 3u || count > SIZE_MAX / sizeof(*records) ||
        ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    records = (ml_dataset_manifest_record*)calloc(count, sizeof(*records));
    if (records == NULL) return ML_STATUS_ERROR;
    for (i = 0u; i < count; ++i) {
        const size_t source_number = count - i;
        const int length = snprintf(records[i].source,
                                    sizeof(records[i].source),
                                    "scale://%06zu", source_number);
        if (length < 0 || (size_t)length >= sizeof(records[i].source)) {
            goto cleanup;
        }
        memcpy(records[i].authorization, "authorized", 11u);
        records[i].sha256[0] = (uint8_t)i;
        records[i].sha256[1] = (uint8_t)(i >> 8u);
        records[i].sha256[2] = (uint8_t)(i >> 16u);
        records[i].sha256[3] = (uint8_t)(i >> 24u);
        records[i].byte_size = (uint64_t)i + 1u;
        records[i].tokenizer = tokenizer;
        records[i].filter_version = ML_DATASET_FILTER_VERSION;
        records[i].split = (uint32_t)(i % 3u) + 1u;
    }
    if (ml_dataset_manifest_validate(records, count, &audit) != ML_STATUS_OK ||
        audit.record_count != (uint64_t)count ||
        audit.exact_duplicate_pairs != 0u ||
        audit.duplicate_source_pairs != 0u) {
        goto cleanup;
    }
    comparisons = ml_dataset_manifest_test_last_index_comparisons();
    comparison_bound = 2u * count * manifest_test_ceil_log2(count);
    if (comparisons == 0u || comparisons > comparison_bound) goto cleanup;

    records[count - 1u].byte_size = records[0].byte_size;
    memcpy(records[count - 1u].sha256, records[0].sha256,
           ML_SHA256_DIGEST_SIZE);
    memcpy(records[count - 1u].source, records[0].source,
           sizeof(records[count - 1u].source));
    if (ml_dataset_manifest_audit_records(records, count, &audit) !=
            ML_STATUS_OK ||
        audit.exact_duplicate_pairs != 1u ||
        audit.cross_split_duplicate_pairs !=
            (records[0].split == records[count - 1u].split ? 0u : 1u) ||
        audit.duplicate_source_pairs != 1u) {
        goto cleanup;
    }

    memset(&audit, 0xa5, sizeof(audit));
    before = audit;
    for (i = 1u; i <= 2u; ++i) {
        ml_dataset_manifest_test_set_fault(ML_DATASET_MANIFEST_FAULT_ALLOCATE,
                                           i);
        if (ml_dataset_manifest_audit_records(records, count, &audit) !=
                ML_STATUS_ERROR ||
            memcmp(&audit, &before, sizeof(audit)) != 0) {
            ml_dataset_manifest_test_reset_fault();
            goto cleanup;
        }
        ml_dataset_manifest_test_reset_fault();
    }
    result = ML_STATUS_OK;

cleanup:
    ml_dataset_manifest_test_reset_fault();
    free(records);
    return result;
}

static ml_status manifest_test_container_codec(void) {
    static const uint8_t train_data[] = { 't', 'r', 'a', 'i', 'n' };
    static const uint8_t validation_data[] = { 'v', 'a', 'l' };
    static const uint8_t test_data[] = { 't', 'e', 's', 't' };
    ml_tokenizer tokenizer;
    ml_dataset_manifest_record records[3];
    ml_dataset_manifest_record permuted[3];
    ml_dataset_manifest_record decoded[3];
    ml_dataset_manifest_record decoded_before[3];
    ml_dataset_manifest_record invalid[3];
    uint8_t encoded[MANIFEST_TEST_CONTAINER_SIZE];
    uint8_t repeated[MANIFEST_TEST_CONTAINER_SIZE];
    uint8_t corrupt[MANIFEST_TEST_CONTAINER_SIZE];
    uint8_t unchanged[MANIFEST_TEST_CONTAINER_SIZE];
    uint8_t identity[ML_SHA256_DIGEST_SIZE];
    uint8_t repeated_identity[ML_SHA256_DIGEST_SIZE];
    uint8_t identity_before[ML_SHA256_DIGEST_SIZE];
    size_t encoded_size = 0u;
    size_t repeated_size = 0u;
    size_t decoded_count = 0u;
    size_t preserved_size = 777u;

    if (ml_dataset_manifest_serialized_size(SIZE_MAX, &preserved_size) !=
            ML_STATUS_INVALID_ARGUMENT ||
        preserved_size != 777u) {
        return ML_STATUS_ERROR;
    }

    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[0], "z://train", "authorized", train_data,
            sizeof(train_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[1], "a://validation", "authorized", validation_data,
            sizeof(validation_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_VALIDATION) != ML_STATUS_OK ||
        ml_dataset_manifest_record_from_bytes(
            &records[2], "m://test", "authorized", test_data,
            sizeof(test_data), &tokenizer, ML_DATASET_FILTER_VERSION,
            ML_DATASET_SPLIT_TEST) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    permuted[0] = records[2];
    permuted[1] = records[0];
    permuted[2] = records[1];
    if (ml_dataset_manifest_serialize(
            records, 3u, encoded, sizeof(encoded), &encoded_size) !=
            ML_STATUS_OK ||
        ml_dataset_manifest_serialize(
            permuted, 3u, repeated, sizeof(repeated), &repeated_size) !=
            ML_STATUS_OK ||
        ml_dataset_manifest_compute_identity(records, 3u, identity) !=
            ML_STATUS_OK ||
        ml_dataset_manifest_compute_identity(permuted, 3u,
                                             repeated_identity) !=
            ML_STATUS_OK ||
        encoded_size != MANIFEST_TEST_CONTAINER_SIZE ||
        repeated_size != MANIFEST_TEST_CONTAINER_SIZE ||
        memcmp(encoded, repeated, sizeof(encoded)) != 0 ||
        memcmp(identity, repeated_identity, sizeof(identity)) != 0 ||
        memcmp(identity,
               encoded + encoded_size - ML_DATASET_MANIFEST_FOOTER_SIZE,
               sizeof(identity)) != 0 ||
        memcmp(encoded, "TEZM", 4u) != 0 ||
        manifest_test_get_u32_le(encoded + 4u) !=
            ML_DATASET_MANIFEST_FORMAT_VERSION ||
        manifest_test_get_u32_le(encoded + 16u) !=
            ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE ||
        ml_dataset_manifest_deserialize(decoded, 3u, &decoded_count,
                                        encoded, sizeof(encoded)) !=
            ML_STATUS_OK ||
        decoded_count != 3u ||
        memcmp(&decoded[0], &records[1], sizeof(records[1])) != 0 ||
        memcmp(&decoded[1], &records[2], sizeof(records[2])) != 0 ||
        memcmp(&decoded[2], &records[0], sizeof(records[0])) != 0) {
        return ML_STATUS_ERROR;
    }

    invalid[0] = records[0];
    invalid[1] = records[1];
    invalid[2] = records[2];
    invalid[2].byte_size = invalid[0].byte_size;
    memcpy(invalid[2].sha256, invalid[0].sha256, ML_SHA256_DIGEST_SIZE);
    memset(repeated, 0xa5, sizeof(repeated));
    memcpy(unchanged, repeated, sizeof(unchanged));
    memset(identity, 0xa5, sizeof(identity));
    memcpy(identity_before, identity, sizeof(identity_before));
    repeated_size = 777u;
    if (ml_dataset_manifest_serialize(
            invalid, 3u, repeated, sizeof(repeated), &repeated_size) !=
            ML_STATUS_INVALID_STATE ||
        ml_dataset_manifest_compute_identity(invalid, 3u, identity) !=
            ML_STATUS_INVALID_STATE ||
        repeated_size != 777u ||
        memcmp(repeated, unchanged, sizeof(repeated)) != 0 ||
        memcmp(identity, identity_before, sizeof(identity)) != 0) {
        return ML_STATUS_ERROR;
    }

    memset(decoded, 0xa5, sizeof(decoded));
    memcpy(decoded_before, decoded, sizeof(decoded));
    decoded_count = 777u;
    if (ml_dataset_manifest_deserialize(decoded, 2u, &decoded_count,
                                        encoded, sizeof(encoded)) !=
            ML_STATUS_INVALID_ARGUMENT ||
        decoded_count != 777u ||
        memcmp(decoded, decoded_before, sizeof(decoded)) != 0) {
        return ML_STATUS_ERROR;
    }

    memcpy(corrupt, encoded, sizeof(corrupt));
    corrupt[20] = 1u;
    if (ml_dataset_manifest_deserialize(decoded, 3u, &decoded_count,
                                        corrupt, sizeof(corrupt)) !=
            ML_STATUS_INVALID_ARGUMENT ||
        decoded_count != 777u ||
        memcmp(decoded, decoded_before, sizeof(decoded)) != 0) {
        return ML_STATUS_ERROR;
    }
    memcpy(corrupt, encoded, sizeof(corrupt));
    corrupt[ML_DATASET_MANIFEST_HEADER_SIZE + 16u] ^= 1u;
    if (ml_dataset_manifest_deserialize(decoded, 3u, &decoded_count,
                                        corrupt, sizeof(corrupt)) !=
            ML_STATUS_INVALID_ARGUMENT ||
        decoded_count != 777u ||
        memcmp(decoded, decoded_before, sizeof(decoded)) != 0) {
        return ML_STATUS_ERROR;
    }
    memcpy(corrupt, encoded, sizeof(corrupt));
    corrupt[sizeof(corrupt) - 1u] ^= 1u;
    if (ml_dataset_manifest_deserialize(decoded, 3u, &decoded_count,
                                        corrupt, sizeof(corrupt)) !=
            ML_STATUS_INVALID_ARGUMENT ||
        decoded_count != 777u ||
        memcmp(decoded, decoded_before, sizeof(decoded)) != 0 ||
        ml_dataset_manifest_deserialize(decoded, 3u, &decoded_count,
                                        encoded, sizeof(encoded) - 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        decoded_count != 777u ||
        memcmp(decoded, decoded_before, sizeof(decoded)) != 0 ||
        ml_dataset_manifest_deserialize(decoded, 3u, &decoded_count,
                                        encoded, sizeof(encoded) + 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        decoded_count != 777u ||
        memcmp(decoded, decoded_before, sizeof(decoded)) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status manifest_test_file_persistence(void) {
    static const char path[] = "ml_manifest_file_test.tezm";
    static const char temporary[] = "ml_manifest_file_test.tezm.tmp.0";
    static const ml_dataset_manifest_fault save_faults[] = {
        ML_DATASET_MANIFEST_FAULT_OPEN,
        ML_DATASET_MANIFEST_FAULT_WRITE,
        ML_DATASET_MANIFEST_FAULT_FLUSH,
        ML_DATASET_MANIFEST_FAULT_SYNC,
        ML_DATASET_MANIFEST_FAULT_CLOSE,
        ML_DATASET_MANIFEST_FAULT_REPLACE,
        ML_DATASET_MANIFEST_FAULT_CLEANUP
    };
    static const ml_dataset_manifest_fault load_faults[] = {
        ML_DATASET_MANIFEST_FAULT_OPEN,
        ML_DATASET_MANIFEST_FAULT_READ,
        ML_DATASET_MANIFEST_FAULT_CLOSE
    };
    static const ml_dataset_manifest_fault post_commit_faults[] = {
        ML_DATASET_MANIFEST_FAULT_AFTER_REPLACE,
        ML_DATASET_MANIFEST_FAULT_DIRECTORY_SYNC,
        ML_DATASET_MANIFEST_FAULT_DIRECTORY_CLOSE
    };
    ml_dataset_manifest_record records[3];
    ml_dataset_manifest_record replacement[3];
    ml_dataset_manifest_record loaded[3];
    ml_dataset_manifest_record before[3];
    ml_dataset_manifest_record* allocated = NULL;
    uint8_t canonical[MANIFEST_TEST_CONTAINER_SIZE];
    uint8_t replacement_canonical[MANIFEST_TEST_CONTAINER_SIZE];
    uint8_t disk[MANIFEST_TEST_CONTAINER_SIZE + 1u];
    uint8_t malformed[MANIFEST_TEST_CONTAINER_SIZE + 1u];
    uint8_t swap[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    size_t canonical_size = 0u;
    size_t replacement_size = 0u;
    size_t disk_size = 0u;
    size_t loaded_count = 0u;
    size_t allocated_count = 0u;
    size_t i = 0u;
    const char* stage = "initial persistence";
    ml_status result = ML_STATUS_ERROR;

    (void)remove(path);
    (void)remove(temporary);
    if (manifest_test_make_records(records) != ML_STATUS_OK ||
        ml_dataset_manifest_serialize(records, 3u, canonical,
                                      sizeof(canonical), &canonical_size) !=
            ML_STATUS_OK ||
        canonical_size != sizeof(canonical) ||
        ml_dataset_manifest_save_file(path, records, 3u) != ML_STATUS_OK ||
        manifest_test_read_file(path, disk, sizeof(disk), &disk_size) !=
            ML_STATUS_OK ||
        disk_size != sizeof(canonical) ||
        memcmp(disk, canonical, sizeof(canonical)) != 0 ||
        ml_dataset_manifest_load_file(path, loaded, 3u, &loaded_count) !=
            ML_STATUS_OK ||
        loaded_count != 3u ||
        strcmp(loaded[0].source, "a://validation") != 0 ||
        strcmp(loaded[1].source, "m://test") != 0 ||
        strcmp(loaded[2].source, "z://train") != 0 ||
        ml_dataset_manifest_load_alloc(path, &allocated,
                                       &allocated_count) != ML_STATUS_OK ||
        allocated_count != 3u ||
        memcmp(allocated, loaded, sizeof(loaded)) != 0) {
        goto cleanup;
    }
    stage = "replacement encoding";
    memcpy(replacement, records, sizeof(replacement));
    replacement[0].sha256[0] ^= 0x5au;
    ++replacement[0].byte_size;
    if (ml_dataset_manifest_serialize(
            replacement, 3u, replacement_canonical,
            sizeof(replacement_canonical), &replacement_size) != ML_STATUS_OK ||
        replacement_size != sizeof(replacement_canonical) ||
        memcmp(replacement_canonical, canonical, sizeof(canonical)) == 0) {
        goto cleanup;
    }
    ml_dataset_manifest_records_free(allocated);
    allocated = NULL;
    allocated_count = 0u;
    stage = "load allocation faults";
    for (i = 1u; i <= 4u; ++i) {
        ml_dataset_manifest_test_set_fault(
            ML_DATASET_MANIFEST_FAULT_ALLOCATE, i);
        if (ml_dataset_manifest_load_alloc(path, &allocated,
                                           &allocated_count) !=
                ML_STATUS_ERROR) {
            ml_dataset_manifest_test_reset_fault();
            goto cleanup;
        }
        ml_dataset_manifest_test_reset_fault();
        if (allocated != NULL || allocated_count != 0u) goto cleanup;
    }

    stage = "precommit save faults";
    for (i = 0u; i < sizeof(save_faults) / sizeof(save_faults[0]); ++i) {
        ml_dataset_manifest_test_set_fault(save_faults[i], 1u);
        if (ml_dataset_manifest_save_file(path, replacement, 3u) !=
                ML_STATUS_IO_ERROR) {
            ml_dataset_manifest_test_reset_fault();
            goto cleanup;
        }
        ml_dataset_manifest_test_reset_fault();
        if (manifest_test_read_file(path, disk, sizeof(disk), &disk_size) !=
                ML_STATUS_OK ||
            disk_size != sizeof(canonical) ||
            memcmp(disk, canonical, sizeof(canonical)) != 0 ||
            !manifest_test_file_absent(temporary)) {
            goto cleanup;
        }
    }

    stage = "save allocation faults";
    for (i = 1u; i <= 7u; ++i) {
        ml_dataset_manifest_test_set_fault(
            ML_DATASET_MANIFEST_FAULT_ALLOCATE, i);
        if (ml_dataset_manifest_save_file(path, replacement, 3u) !=
                ML_STATUS_ERROR) {
            ml_dataset_manifest_test_reset_fault();
            goto cleanup;
        }
        ml_dataset_manifest_test_reset_fault();
        if (manifest_test_read_file(path, disk, sizeof(disk), &disk_size) !=
                ML_STATUS_OK ||
            disk_size != sizeof(canonical) ||
            memcmp(disk, canonical, sizeof(canonical)) != 0 ||
            !manifest_test_file_absent(temporary)) {
            goto cleanup;
        }
    }

    stage = "postcommit save faults";
    for (i = 0u;
         i < sizeof(post_commit_faults) / sizeof(post_commit_faults[0]);
         ++i) {
        ml_dataset_manifest_test_set_fault(post_commit_faults[i], 1u);
        if (ml_dataset_manifest_save_file(path, replacement, 3u) !=
                ML_STATUS_OK) {
            ml_dataset_manifest_test_reset_fault();
            goto cleanup;
        }
        ml_dataset_manifest_test_reset_fault();
        if (manifest_test_read_file(path, disk, sizeof(disk), &disk_size) !=
                ML_STATUS_OK ||
            disk_size != sizeof(replacement_canonical) ||
            memcmp(disk, replacement_canonical,
                   sizeof(replacement_canonical)) != 0 ||
            !manifest_test_file_absent(temporary) ||
            manifest_test_write_file(path, canonical, sizeof(canonical)) !=
                ML_STATUS_OK) {
            goto cleanup;
        }
    }

    stage = "load I/O faults";
    memset(loaded, 0xa5, sizeof(loaded));
    memcpy(before, loaded, sizeof(before));
    loaded_count = 777u;
    for (i = 0u; i < sizeof(load_faults) / sizeof(load_faults[0]); ++i) {
        ml_dataset_manifest_test_set_fault(load_faults[i], 1u);
        if (ml_dataset_manifest_load_file(path, loaded, 3u, &loaded_count) !=
                ML_STATUS_IO_ERROR) {
            ml_dataset_manifest_test_reset_fault();
            goto cleanup;
        }
        ml_dataset_manifest_test_reset_fault();
        if (loaded_count != 777u ||
            memcmp(loaded, before, sizeof(loaded)) != 0) {
            goto cleanup;
        }
    }
    for (i = 1u; i <= 3u; ++i) {
        ml_dataset_manifest_test_set_fault(
            ML_DATASET_MANIFEST_FAULT_ALLOCATE, i);
        if (ml_dataset_manifest_load_file(path, loaded, 3u, &loaded_count) !=
                ML_STATUS_ERROR) {
            ml_dataset_manifest_test_reset_fault();
            goto cleanup;
        }
        ml_dataset_manifest_test_reset_fault();
        if (loaded_count != 777u ||
            memcmp(loaded, before, sizeof(loaded)) != 0) {
            goto cleanup;
        }
    }

    memcpy(malformed, canonical, sizeof(canonical));
    malformed[sizeof(canonical)] = 0x5au;
    if (manifest_test_write_file(path, malformed, sizeof(malformed)) !=
            ML_STATUS_OK ||
        ml_dataset_manifest_load_file(path, loaded, 3u, &loaded_count) !=
            ML_STATUS_INVALID_STATE ||
        loaded_count != 777u || memcmp(loaded, before, sizeof(loaded)) != 0 ||
        manifest_test_write_file(path, canonical, sizeof(canonical) - 1u) !=
            ML_STATUS_OK ||
        ml_dataset_manifest_load_file(path, loaded, 3u, &loaded_count) !=
            ML_STATUS_INVALID_STATE ||
        loaded_count != 777u || memcmp(loaded, before, sizeof(loaded)) != 0) {
        goto cleanup;
    }

    memcpy(malformed, canonical, sizeof(canonical));
    malformed[ML_DATASET_MANIFEST_HEADER_SIZE + 16u] ^= 1u;
    if (manifest_test_write_file(path, malformed, sizeof(canonical)) !=
            ML_STATUS_OK ||
        ml_dataset_manifest_load_file(path, loaded, 3u, &loaded_count) !=
            ML_STATUS_INVALID_STATE ||
        loaded_count != 777u || memcmp(loaded, before, sizeof(loaded)) != 0) {
        goto cleanup;
    }

    memcpy(malformed, canonical, sizeof(canonical));
    memcpy(swap, malformed + ML_DATASET_MANIFEST_HEADER_SIZE, sizeof(swap));
    memcpy(malformed + ML_DATASET_MANIFEST_HEADER_SIZE,
           malformed + ML_DATASET_MANIFEST_HEADER_SIZE + sizeof(swap),
           sizeof(swap));
    memcpy(malformed + ML_DATASET_MANIFEST_HEADER_SIZE + sizeof(swap), swap,
           sizeof(swap));
    if (ml_sha256_digest(malformed,
                         sizeof(canonical) - ML_SHA256_DIGEST_SIZE,
                         digest) != ML_STATUS_OK) {
        goto cleanup;
    }
    memcpy(malformed + sizeof(canonical) - ML_SHA256_DIGEST_SIZE, digest,
           sizeof(digest));
    if (manifest_test_write_file(path, malformed, sizeof(canonical)) !=
            ML_STATUS_OK ||
        ml_dataset_manifest_load_file(path, loaded, 3u, &loaded_count) !=
            ML_STATUS_INVALID_STATE ||
        loaded_count != 777u || memcmp(loaded, before, sizeof(loaded)) != 0 ||
        manifest_test_write_file(path, canonical, sizeof(canonical)) !=
            ML_STATUS_OK) {
        goto cleanup;
    }

    if (ml_dataset_manifest_save_file(
            path, records, ML_DATASET_MANIFEST_MAX_RECORDS + 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_dataset_manifest_load_file(path, loaded, 2u, &loaded_count) !=
            ML_STATUS_INVALID_ARGUMENT ||
        loaded_count != 777u || memcmp(loaded, before, sizeof(loaded)) != 0) {
        goto cleanup;
    }
    result = ML_STATUS_OK;

cleanup:
    if (result != ML_STATUS_OK) printf("manifest persistence stage: %s (%zu)\n", stage, i);
    ml_dataset_manifest_test_reset_fault();
    ml_dataset_manifest_records_free(allocated);
    (void)remove(path);
    (void)remove(temporary);
    return result;
}

ml_status ml_run_dataset_manifest_tests(void) {
#define MANIFEST_RUN_TEST(test) \
    do { \
        if ((test)() != ML_STATUS_OK) { \
            printf("[FAIL] dataset manifest test: %s\n", #test); \
            return ML_STATUS_ERROR; \
        } \
    } while (0)
    MANIFEST_RUN_TEST(manifest_test_record_construction);
    MANIFEST_RUN_TEST(manifest_test_rejects_invalid_transactionally);
    MANIFEST_RUN_TEST(manifest_test_record_codec);
    MANIFEST_RUN_TEST(manifest_test_audit_and_contamination);
    MANIFEST_RUN_TEST(manifest_test_audit_failure_preserves_output);
    MANIFEST_RUN_TEST(manifest_test_indexed_scale_and_failures);
    MANIFEST_RUN_TEST(manifest_test_container_codec);
    MANIFEST_RUN_TEST(manifest_test_file_persistence);
#undef MANIFEST_RUN_TEST
    printf("[PASS] dataset manifest tests\n");
    return ML_STATUS_OK;
}
