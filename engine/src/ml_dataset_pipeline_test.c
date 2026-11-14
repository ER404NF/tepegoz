#include "ml_dataset_pipeline_test.h"

#include <stdio.h>
#include <string.h>

#include "ml_dataset_pipeline.h"
#include "ml_tokenizer.h"

#define PIPELINE_TEST_RECORDS 15u
#define PIPELINE_ACCEPTED_RECORDS 4u

static const char k_pipeline_accepted_manifest[] =
    "ml_pipeline_accepted.tezm";

static const char* const k_pipeline_paths[14] = {
    "ml_pipeline_00_train.txt",
    "ml_pipeline_01_validation.txt",
    "ml_pipeline_02_test.txt",
    "ml_pipeline_03_exact.txt",
    "ml_pipeline_04_contamination.txt",
    "ml_pipeline_05_near_keep.txt",
    "ml_pipeline_06_near_drop.txt",
    "ml_pipeline_07_near_contamination.txt",
    "ml_pipeline_08_invalid_utf8.txt",
    "ml_pipeline_09_language.txt",
    "ml_pipeline_10_quality.txt",
    "ml_pipeline_11_unsafe.txt",
    "ml_pipeline_12_personal.txt",
    "ml_pipeline_13_empty.txt"
};

static const uint8_t k_train[] = "unique training text alpha";
static const uint8_t k_validation[] = "unique validation text beta";
static const uint8_t k_test[] = "unique testing text gamma";
static const uint8_t k_near_keep[] = "Near    Duplicate TEXT sample";
static const uint8_t k_near_drop[] = "near duplicate text sample";
static const uint8_t k_near_contamination[] =
    "UNIQUE    VALIDATION TEXT BETA";
static const uint8_t k_invalid_utf8[] = {
    0xc3u, 0x28u, 'i', 'n', 'v', 'a', 'l', 'i', 'd'
};
static const uint8_t k_language[] = {
    0xceu, 0xb3u, 0xceu, 0xb5u, 0xceu, 0xb9u, 0xceu, 0xacu,
    0xcfu, 0x83u, 0xceu, 0xbfu, 0xcfu, 0x85u
};
static const uint8_t k_quality[] = "short";
static const uint8_t k_unsafe[] =
    "This contains malware payload for testing.";
static const uint8_t k_personal[] =
    "Contact user@example.com for details.";

static ml_status pipeline_test_write(const char* path,
                                     const uint8_t* data,
                                     size_t size) {
    FILE* file = fopen(path, "wb");
    int ok;
    if (file == NULL) return ML_STATUS_IO_ERROR;
    ok = size == 0u || fwrite(data, 1u, size, file) == size;
    if (fclose(file) != 0) ok = 0;
    return ok ? ML_STATUS_OK : ML_STATUS_IO_ERROR;
}

static void pipeline_test_cleanup(void) {
    size_t i;
    for (i = 0u; i < sizeof(k_pipeline_paths) / sizeof(k_pipeline_paths[0]);
         ++i) {
        (void)remove(k_pipeline_paths[i]);
    }
    (void)remove(k_pipeline_accepted_manifest);
    (void)remove("ml_pipeline_accepted.tezm.tmp.0");
}

static ml_status pipeline_test_prepare_files(void) {
    if (pipeline_test_write(k_pipeline_paths[0], k_train,
                            sizeof(k_train) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[1], k_validation,
                            sizeof(k_validation) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[2], k_test,
                            sizeof(k_test) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[3], k_train,
                            sizeof(k_train) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[4], k_test,
                            sizeof(k_test) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[5], k_near_keep,
                            sizeof(k_near_keep) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[6], k_near_drop,
                            sizeof(k_near_drop) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[7], k_near_contamination,
                            sizeof(k_near_contamination) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[8], k_invalid_utf8,
                            sizeof(k_invalid_utf8)) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[9], k_language,
                            sizeof(k_language)) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[10], k_quality,
                            sizeof(k_quality) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[11], k_unsafe,
                            sizeof(k_unsafe) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[12], k_personal,
                            sizeof(k_personal) - 1u) != ML_STATUS_OK ||
        pipeline_test_write(k_pipeline_paths[13], NULL, 0u) != ML_STATUS_OK) {
        return ML_STATUS_IO_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status pipeline_test_prepare_records(
    ml_dataset_manifest_record records[PIPELINE_TEST_RECORDS]) {
    static const ml_dataset_split splits[14] = {
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_VALIDATION,
        ML_DATASET_SPLIT_TEST,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_TRAIN
    };
    ml_tokenizer tokenizer;
    size_t i;
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    for (i = 0u; i < 14u; ++i) {
        if (ml_dataset_manifest_record_from_file(
                &records[i], k_pipeline_paths[i], "owner-authorized",
                &tokenizer, ML_DATASET_FILTER_VERSION, splits[i]) !=
            ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }
    }
    if (ml_dataset_manifest_record_from_file(
            &records[14], k_pipeline_paths[0], "owner-authorized", &tokenizer,
            ML_DATASET_FILTER_VERSION, ML_DATASET_SPLIT_TRAIN) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static int pipeline_test_outcomes_match(
    const ml_dataset_policy_outcome outcomes[PIPELINE_TEST_RECORDS]) {
    static const uint32_t expected[PIPELINE_TEST_RECORDS] = {
        ML_DATASET_REASON_ACCEPTED,
        ML_DATASET_REASON_ACCEPTED,
        ML_DATASET_REASON_ACCEPTED,
        ML_DATASET_REASON_EXACT_DUPLICATE,
        ML_DATASET_REASON_EVALUATION_CONTAMINATION,
        ML_DATASET_REASON_ACCEPTED,
        ML_DATASET_REASON_NEAR_DUPLICATE,
        ML_DATASET_REASON_EVALUATION_CONTAMINATION,
        ML_DATASET_REASON_INVALID_UTF8,
        ML_DATASET_REASON_LANGUAGE_UNDETERMINED,
        ML_DATASET_REASON_LOW_QUALITY,
        ML_DATASET_REASON_UNSAFE_CONTENT,
        ML_DATASET_REASON_PERSONAL_DATA,
        ML_DATASET_REASON_EMPTY_SOURCE,
        ML_DATASET_REASON_DUPLICATE_SOURCE
    };
    size_t i;
    for (i = 0u; i < PIPELINE_TEST_RECORDS; ++i) {
        if (outcomes[i].reason != expected[i]) return 0;
    }
    return 1;
}

static ml_status pipeline_test_policy_and_reconciliation(void) {
    ml_dataset_manifest_record records[PIPELINE_TEST_RECORDS];
    ml_dataset_policy_outcome outcomes[PIPELINE_TEST_RECORDS];
    ml_dataset_reconciliation reconciliation;
    uint64_t accepted_bytes;
    size_t i;
    if (pipeline_test_prepare_files() != ML_STATUS_OK ||
        pipeline_test_prepare_records(records) != ML_STATUS_OK ||
        ml_dataset_policy_evaluate(records, PIPELINE_TEST_RECORDS, outcomes,
                                   PIPELINE_TEST_RECORDS,
                                   &reconciliation) != ML_STATUS_OK ||
        !pipeline_test_outcomes_match(outcomes)) {
        return ML_STATUS_ERROR;
    }
    accepted_bytes = (uint64_t)(sizeof(k_train) - 1u) +
                     (uint64_t)(sizeof(k_validation) - 1u) +
                     (uint64_t)(sizeof(k_test) - 1u) +
                     (uint64_t)(sizeof(k_near_keep) - 1u);
    if (reconciliation.policy_version != ML_DATASET_POLICY_VERSION ||
        reconciliation.filter_version != ML_DATASET_FILTER_VERSION ||
        reconciliation.input_sources != PIPELINE_TEST_RECORDS ||
        reconciliation.accepted_sources != 4u ||
        reconciliation.rejected_sources != 11u ||
        reconciliation.accepted_bytes != accepted_bytes ||
        reconciliation.rejected_bytes !=
            reconciliation.input_bytes - accepted_bytes ||
        reconciliation.split_records[0] != 2u ||
        reconciliation.split_records[1] != 1u ||
        reconciliation.split_records[2] != 1u ||
        reconciliation.split_tokens[0] != reconciliation.split_bytes[0] ||
        reconciliation.split_tokens[1] != reconciliation.split_bytes[1] ||
        reconciliation.split_tokens[2] != reconciliation.split_bytes[2] ||
        reconciliation.reason_sources[ML_DATASET_REASON_ACCEPTED] != 4u ||
        reconciliation.reason_sources[
            ML_DATASET_REASON_EVALUATION_CONTAMINATION] != 2u) {
        return ML_STATUS_ERROR;
    }
    for (i = 0u; i < (size_t)ML_DATASET_REASON_COUNT; ++i) {
        if (strcmp(ml_dataset_reason_to_string((ml_dataset_reason)i),
                   "unknown") == 0 || reconciliation.reason_sources[i] == 0u) {
            return ML_STATUS_ERROR;
        }
    }
    return ML_STATUS_OK;
}

static ml_status pipeline_test_failure_preservation(void) {
    ml_dataset_manifest_record records[PIPELINE_TEST_RECORDS];
    ml_dataset_policy_outcome outcomes[PIPELINE_TEST_RECORDS];
    ml_dataset_policy_outcome before[PIPELINE_TEST_RECORDS];
    ml_dataset_reconciliation reconciliation;
    ml_dataset_reconciliation reconciliation_before;
    size_t occurrence;
    if (pipeline_test_prepare_records(records) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    memset(outcomes, 0xa5, sizeof(outcomes));
    memcpy(before, outcomes, sizeof(before));
    memset(&reconciliation, 0x5a, sizeof(reconciliation));
    reconciliation_before = reconciliation;
    for (occurrence = 1u; occurrence <= 2u; ++occurrence) {
        ml_dataset_pipeline_test_fail_allocation(occurrence);
        if (ml_dataset_policy_evaluate(records, PIPELINE_TEST_RECORDS,
                                       outcomes, PIPELINE_TEST_RECORDS,
                                       &reconciliation) != ML_STATUS_ERROR) {
            ml_dataset_pipeline_test_reset_faults();
            return ML_STATUS_ERROR;
        }
        ml_dataset_pipeline_test_reset_faults();
        if (memcmp(outcomes, before, sizeof(outcomes)) != 0 ||
            memcmp(&reconciliation, &reconciliation_before,
                   sizeof(reconciliation)) != 0) {
            return ML_STATUS_ERROR;
        }
    }
    if (pipeline_test_write(k_pipeline_paths[0], k_test,
                            sizeof(k_test) - 1u) != ML_STATUS_OK ||
        ml_dataset_policy_evaluate(records, PIPELINE_TEST_RECORDS, outcomes,
                                   PIPELINE_TEST_RECORDS,
                                   &reconciliation) != ML_STATUS_INVALID_STATE ||
        memcmp(outcomes, before, sizeof(outcomes)) != 0 ||
        memcmp(&reconciliation, &reconciliation_before,
               sizeof(reconciliation)) != 0 ||
        pipeline_test_write(k_pipeline_paths[0], k_train,
                            sizeof(k_train) - 1u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    records[1].filter_version = ML_DATASET_FILTER_VERSION + 1u;
    if (ml_dataset_policy_evaluate(records, PIPELINE_TEST_RECORDS, outcomes,
                                   PIPELINE_TEST_RECORDS,
                                   &reconciliation) != ML_STATUS_INVALID_STATE ||
        memcmp(outcomes, before, sizeof(outcomes)) != 0 ||
        memcmp(&reconciliation, &reconciliation_before,
               sizeof(reconciliation)) != 0) {
        return ML_STATUS_ERROR;
    }
    records[1].filter_version = ML_DATASET_FILTER_VERSION;
    if (ml_dataset_policy_evaluate(
            records, PIPELINE_TEST_RECORDS,
            (ml_dataset_policy_outcome*)(void*)records,
            PIPELINE_TEST_RECORDS, &reconciliation) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(records[0].source, k_pipeline_paths[0],
               strlen(k_pipeline_paths[0]) + 1u) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status pipeline_test_accepted_manifest_build(void) {
    ml_dataset_manifest_record records[PIPELINE_TEST_RECORDS];
    ml_dataset_manifest_record permuted[PIPELINE_TEST_RECORDS];
    ml_dataset_manifest_record accepted[PIPELINE_TEST_RECORDS];
    ml_dataset_manifest_record repeated[PIPELINE_TEST_RECORDS];
    ml_dataset_manifest_record loaded[PIPELINE_TEST_RECORDS];
    ml_dataset_manifest_record before[PIPELINE_TEST_RECORDS];
    ml_dataset_reconciliation reconciliation;
    ml_dataset_reconciliation repeated_reconciliation;
    ml_dataset_reconciliation reconciliation_before;
    size_t accepted_count = 0u;
    size_t repeated_count = 0u;
    size_t loaded_count = 0u;
    size_t occurrence;
    size_t i;
    if (pipeline_test_prepare_records(records) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    for (i = 0u; i < PIPELINE_TEST_RECORDS; ++i) {
        permuted[i] = records[PIPELINE_TEST_RECORDS - 1u - i];
    }
    if (ml_dataset_build_accepted_manifest(
            records, PIPELINE_TEST_RECORDS, accepted,
            PIPELINE_TEST_RECORDS, &accepted_count,
            &reconciliation) != ML_STATUS_OK ||
        ml_dataset_build_accepted_manifest(
            permuted, PIPELINE_TEST_RECORDS, repeated,
            PIPELINE_TEST_RECORDS, &repeated_count,
            &repeated_reconciliation) != ML_STATUS_OK ||
        accepted_count != PIPELINE_ACCEPTED_RECORDS ||
        repeated_count != accepted_count ||
        memcmp(accepted, repeated,
               accepted_count * sizeof(*accepted)) != 0 ||
        memcmp(&reconciliation, &repeated_reconciliation,
               sizeof(reconciliation)) != 0 ||
        strcmp(accepted[0].source, k_pipeline_paths[0]) != 0 ||
        strcmp(accepted[1].source, k_pipeline_paths[1]) != 0 ||
        strcmp(accepted[2].source, k_pipeline_paths[2]) != 0 ||
        strcmp(accepted[3].source, k_pipeline_paths[5]) != 0 ||
        ml_dataset_manifest_save_file(k_pipeline_accepted_manifest, accepted,
                                      accepted_count) != ML_STATUS_OK ||
        ml_dataset_manifest_load_file(k_pipeline_accepted_manifest, loaded,
                                      PIPELINE_TEST_RECORDS,
                                      &loaded_count) != ML_STATUS_OK ||
        loaded_count != accepted_count ||
        memcmp(loaded, accepted,
               accepted_count * sizeof(*accepted)) != 0) {
        return ML_STATUS_ERROR;
    }

    memset(accepted, 0xa5, sizeof(accepted));
    memcpy(before, accepted, sizeof(before));
    accepted_count = 777u;
    memset(&reconciliation, 0x5a, sizeof(reconciliation));
    reconciliation_before = reconciliation;
    for (occurrence = 1u; occurrence <= 4u; ++occurrence) {
        ml_dataset_pipeline_test_fail_allocation(occurrence);
        if (ml_dataset_build_accepted_manifest(
                records, PIPELINE_TEST_RECORDS, accepted,
                PIPELINE_TEST_RECORDS, &accepted_count,
                &reconciliation) != ML_STATUS_ERROR) {
            ml_dataset_pipeline_test_reset_faults();
            return ML_STATUS_ERROR;
        }
        ml_dataset_pipeline_test_reset_faults();
        if (accepted_count != 777u ||
            memcmp(accepted, before, sizeof(accepted)) != 0 ||
            memcmp(&reconciliation, &reconciliation_before,
                   sizeof(reconciliation)) != 0) {
            return ML_STATUS_ERROR;
        }
    }
    if (ml_dataset_build_accepted_manifest(
            records, PIPELINE_TEST_RECORDS, accepted,
            PIPELINE_TEST_RECORDS - 1u, &accepted_count,
            &reconciliation) != ML_STATUS_INVALID_ARGUMENT ||
        accepted_count != 777u ||
        memcmp(accepted, before, sizeof(accepted)) != 0 ||
        memcmp(&reconciliation, &reconciliation_before,
               sizeof(reconciliation)) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status pipeline_test_materialize_top_dataset(void) {
    ml_dataset_manifest_record records[PIPELINE_TEST_RECORDS];
    ml_dataset_manifest_record accepted[PIPELINE_TEST_RECORDS];
    ml_dataset_reconciliation reconciliation;
    top_dataset dataset;
    top_dataset before;
    uint8_t prior_bytes[256];
    size_t accepted_count = 0u;
    size_t expected_size;
    size_t offset;
    size_t occurrence;
    ml_status result = ML_STATUS_ERROR;
    top_dataset_set_empty(&dataset);
    if (pipeline_test_prepare_records(records) != ML_STATUS_OK ||
        ml_dataset_build_accepted_manifest(
            records, PIPELINE_TEST_RECORDS, accepted,
            PIPELINE_TEST_RECORDS, &accepted_count,
            &reconciliation) != ML_STATUS_OK ||
        accepted_count != PIPELINE_ACCEPTED_RECORDS ||
        ml_dataset_materialize_top_dataset(accepted, accepted_count,
                                           &dataset) != ML_STATUS_OK) {
        goto cleanup;
    }
    expected_size = (sizeof(k_train) - 1u) + (sizeof(k_near_keep) - 1u) +
                    (sizeof(k_validation) - 1u) + (sizeof(k_test) - 1u);
    offset = 0u;
    if (!top_dataset_is_valid(&dataset) || dataset.n != expected_size ||
        dataset.train_n !=
            (sizeof(k_train) - 1u) + (sizeof(k_near_keep) - 1u) ||
        dataset.val_n != sizeof(k_validation) - 1u ||
        dataset.test_n != sizeof(k_test) - 1u ||
        memcmp(dataset.tokens + offset, k_train,
               sizeof(k_train) - 1u) != 0) {
        goto cleanup;
    }
    offset += sizeof(k_train) - 1u;
    if (memcmp(dataset.tokens + offset, k_near_keep,
               sizeof(k_near_keep) - 1u) != 0) {
        goto cleanup;
    }
    offset += sizeof(k_near_keep) - 1u;
    if (memcmp(dataset.tokens + offset, k_validation,
               sizeof(k_validation) - 1u) != 0) {
        goto cleanup;
    }
    offset += sizeof(k_validation) - 1u;
    if (memcmp(dataset.tokens + offset, k_test,
               sizeof(k_test) - 1u) != 0) {
        goto cleanup;
    }
    before = dataset;
    if (dataset.n > sizeof(prior_bytes)) goto cleanup;
    memcpy(prior_bytes, dataset.tokens, dataset.n);
    for (occurrence = 1u; occurrence <= 5u; ++occurrence) {
        ml_dataset_pipeline_test_fail_allocation(occurrence);
        if (ml_dataset_materialize_top_dataset(
                accepted, accepted_count, &dataset) != ML_STATUS_ERROR) {
            ml_dataset_pipeline_test_reset_faults();
            goto cleanup;
        }
        ml_dataset_pipeline_test_reset_faults();
        if (memcmp(&dataset, &before, sizeof(dataset)) != 0 ||
            memcmp(dataset.tokens, prior_bytes, dataset.n) != 0) {
            goto cleanup;
        }
    }
    if (pipeline_test_write(k_pipeline_paths[0], k_test,
                            sizeof(k_test) - 1u) != ML_STATUS_OK ||
        ml_dataset_materialize_top_dataset(accepted, accepted_count,
                                           &dataset) !=
            ML_STATUS_INVALID_STATE ||
        memcmp(&dataset, &before, sizeof(dataset)) != 0 ||
        memcmp(dataset.tokens, prior_bytes, dataset.n) != 0 ||
        pipeline_test_write(k_pipeline_paths[0], k_train,
                            sizeof(k_train) - 1u) != ML_STATUS_OK) {
        goto cleanup;
    }
    result = ML_STATUS_OK;

cleanup:
    ml_dataset_pipeline_test_reset_faults();
    top_dataset_free(&dataset);
    return result;
}

ml_status ml_run_dataset_pipeline_tests(void) {
    ml_status status = ML_STATUS_ERROR;
    pipeline_test_cleanup();
    if (pipeline_test_policy_and_reconciliation() == ML_STATUS_OK &&
        pipeline_test_failure_preservation() == ML_STATUS_OK &&
        pipeline_test_accepted_manifest_build() == ML_STATUS_OK &&
        pipeline_test_materialize_top_dataset() == ML_STATUS_OK) {
        status = ML_STATUS_OK;
    }
    ml_dataset_pipeline_test_reset_faults();
    pipeline_test_cleanup();
    if (status != ML_STATUS_OK) {
        printf("[FAIL] dataset pipeline tests\n");
        return ML_STATUS_ERROR;
    }
    printf("[PASS] dataset pipeline tests\n");
    return ML_STATUS_OK;
}
