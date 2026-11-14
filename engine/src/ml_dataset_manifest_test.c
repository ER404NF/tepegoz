#include "ml_dataset_manifest_test.h"

#include <stdio.h>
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
    size_t i;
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
        encoded_size != MANIFEST_TEST_CONTAINER_SIZE ||
        repeated_size != MANIFEST_TEST_CONTAINER_SIZE ||
        memcmp(encoded, repeated, sizeof(encoded)) != 0 ||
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
    repeated_size = 777u;
    if (ml_dataset_manifest_serialize(
            invalid, 3u, repeated, sizeof(repeated), &repeated_size) !=
            ML_STATUS_INVALID_STATE ||
        repeated_size != 777u ||
        memcmp(repeated, unchanged, sizeof(repeated)) != 0) {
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

ml_status ml_run_dataset_manifest_tests(void) {
    if (manifest_test_record_construction() != ML_STATUS_OK ||
        manifest_test_rejects_invalid_transactionally() != ML_STATUS_OK ||
        manifest_test_record_codec() != ML_STATUS_OK ||
        manifest_test_audit_and_contamination() != ML_STATUS_OK ||
        manifest_test_audit_failure_preserves_output() != ML_STATUS_OK ||
        manifest_test_container_codec() != ML_STATUS_OK) {
        printf("[FAIL] dataset manifest tests\n");
        return ML_STATUS_ERROR;
    }
    printf("[PASS] dataset manifest tests\n");
    return ML_STATUS_OK;
}
