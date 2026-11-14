#include "ml_dataset_manifest_test.h"

#include <stdio.h>
#include <string.h>

#include "ml_dataset_manifest.h"

static int manifest_record_is_empty(const ml_dataset_manifest_record* record) {
    ml_dataset_manifest_record empty;
    ml_dataset_manifest_record_set_empty(&empty);
    return record != NULL && memcmp(record, &empty, sizeof(empty)) == 0;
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

ml_status ml_run_dataset_manifest_tests(void) {
    if (manifest_test_record_construction() != ML_STATUS_OK ||
        manifest_test_rejects_invalid_transactionally() != ML_STATUS_OK ||
        manifest_test_audit_and_contamination() != ML_STATUS_OK ||
        manifest_test_audit_failure_preserves_output() != ML_STATUS_OK) {
        printf("[FAIL] dataset manifest tests\n");
        return ML_STATUS_ERROR;
    }
    printf("[PASS] dataset manifest tests\n");
    return ML_STATUS_OK;
}
