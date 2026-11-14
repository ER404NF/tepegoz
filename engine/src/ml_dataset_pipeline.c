#include "ml_dataset_pipeline.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PIPELINE_BUFFER_SIZE 4096u

typedef struct {
    size_t index;
    const char* source;
    uint64_t byte_size;
    uint32_t split;
    uint8_t exact_sha256[ML_SHA256_DIGEST_SIZE];
    uint8_t normalized_sha256[ML_SHA256_DIGEST_SIZE];
} pipeline_entry;

typedef struct {
    ml_sha256_context sha;
    uint8_t buffer[PIPELINE_BUFFER_SIZE];
    size_t size;
    int have_content;
    int pending_space;
} pipeline_normalizer;

typedef struct {
    unsigned utf8_remaining;
    uint8_t utf8_min;
    uint8_t utf8_max;
    uint64_t ascii_letters;
    uint64_t nonascii_leads;
    uint64_t good_bytes;
    uint64_t controls;
    size_t unsafe_a;
    size_t unsafe_b;
    int unsafe_found;
    uint64_t email_local;
    uint64_t email_domain;
    uint64_t email_tld;
    int email_in_domain;
    int email_has_dot;
    int personal_data_found;
} pipeline_text_state;

typedef struct {
    ml_dataset_shard shard;
    const char* source;
} pipeline_shard_stage;

static size_t g_pipeline_allocation_failure = 0u;
static size_t g_pipeline_allocation_count = 0u;

void ml_dataset_pipeline_test_fail_allocation(size_t occurrence) {
    g_pipeline_allocation_failure = occurrence;
    g_pipeline_allocation_count = 0u;
}

void ml_dataset_pipeline_test_reset_faults(void) {
    ml_dataset_pipeline_test_fail_allocation(0u);
}

static void* pipeline_malloc(size_t size) {
    ++g_pipeline_allocation_count;
    if (g_pipeline_allocation_failure > 0u &&
        g_pipeline_allocation_count == g_pipeline_allocation_failure) {
        return NULL;
    }
    return malloc(size);
}

static int pipeline_ranges_overlap(const void* a, size_t a_size,
                                   const void* b, size_t b_size) {
    uintptr_t a_start;
    uintptr_t b_start;
    if (a == NULL || b == NULL || a_size == 0u || b_size == 0u) return 0;
    a_start = (uintptr_t)a;
    b_start = (uintptr_t)b;
    if (a_size > UINTPTR_MAX - a_start || b_size > UINTPTR_MAX - b_start) {
        return 1;
    }
    return a_start < b_start + b_size && b_start < a_start + a_size;
}

static int pipeline_tokenizers_equal(const ml_tokenizer* a,
                                     const ml_tokenizer* b) {
    return a != NULL && b != NULL && a->version == b->version &&
           a->kind == b->kind && a->vocab_size == b->vocab_size &&
           a->bos_token == b->bos_token && a->eos_token == b->eos_token &&
           a->pad_token == b->pad_token && a->unk_token == b->unk_token;
}

const char* ml_dataset_reason_to_string(ml_dataset_reason reason) {
    switch (reason) {
        case ML_DATASET_REASON_ACCEPTED: return "accepted";
        case ML_DATASET_REASON_EMPTY_SOURCE: return "empty_source";
        case ML_DATASET_REASON_DUPLICATE_SOURCE: return "duplicate_source";
        case ML_DATASET_REASON_EXACT_DUPLICATE: return "exact_duplicate";
        case ML_DATASET_REASON_NEAR_DUPLICATE: return "near_duplicate";
        case ML_DATASET_REASON_EVALUATION_CONTAMINATION:
            return "evaluation_contamination";
        case ML_DATASET_REASON_INVALID_UTF8: return "invalid_utf8";
        case ML_DATASET_REASON_LANGUAGE_UNDETERMINED:
            return "language_undetermined";
        case ML_DATASET_REASON_LOW_QUALITY: return "low_quality";
        case ML_DATASET_REASON_UNSAFE_CONTENT: return "unsafe_content";
        case ML_DATASET_REASON_PERSONAL_DATA: return "personal_data";
        default: return "unknown";
    }
}

static int pipeline_checked_add(uint64_t* value, uint64_t amount) {
    if (value == NULL || *value > UINT64_MAX - amount) return 0;
    *value += amount;
    return 1;
}

static int pipeline_normalizer_flush(pipeline_normalizer* normalizer) {
    if (normalizer->size == 0u) return 1;
    if (ml_sha256_update(&normalizer->sha, normalizer->buffer,
                         normalizer->size) != ML_STATUS_OK) {
        return 0;
    }
    normalizer->size = 0u;
    return 1;
}

static int pipeline_normalizer_emit(pipeline_normalizer* normalizer,
                                    uint8_t value) {
    if (normalizer->size == sizeof(normalizer->buffer) &&
        !pipeline_normalizer_flush(normalizer)) {
        return 0;
    }
    normalizer->buffer[normalizer->size++] = value;
    return 1;
}

static int pipeline_normalizer_update(pipeline_normalizer* normalizer,
                                      uint8_t value) {
    const int whitespace = value == (uint8_t)' ' || value == (uint8_t)'\t' ||
                           value == (uint8_t)'\r' || value == (uint8_t)'\n' ||
                           value == (uint8_t)'\f' || value == (uint8_t)'\v';
    if (whitespace) {
        if (normalizer->have_content) normalizer->pending_space = 1;
        return 1;
    }
    if (normalizer->pending_space) {
        if (!pipeline_normalizer_emit(normalizer, (uint8_t)' ')) return 0;
        normalizer->pending_space = 0;
    }
    if (value >= (uint8_t)'A' && value <= (uint8_t)'Z') {
        value = (uint8_t)(value + ((uint8_t)'a' - (uint8_t)'A'));
    }
    if (!pipeline_normalizer_emit(normalizer, value)) return 0;
    normalizer->have_content = 1;
    return 1;
}

static int pipeline_match_pattern(size_t* matched,
                                  const char* pattern,
                                  uint8_t value) {
    const size_t length = strlen(pattern);
    if (value >= (uint8_t)'A' && value <= (uint8_t)'Z') {
        value = (uint8_t)(value + ((uint8_t)'a' - (uint8_t)'A'));
    }
    if (value == (uint8_t)pattern[*matched]) {
        ++*matched;
    } else {
        *matched = value == (uint8_t)pattern[0] ? 1u : 0u;
    }
    if (*matched == length) {
        *matched = 0u;
        return 1;
    }
    return 0;
}

static int pipeline_is_ascii_alpha(uint8_t value) {
    return (value >= (uint8_t)'A' && value <= (uint8_t)'Z') ||
           (value >= (uint8_t)'a' && value <= (uint8_t)'z');
}

static int pipeline_is_ascii_digit(uint8_t value) {
    return value >= (uint8_t)'0' && value <= (uint8_t)'9';
}

static int pipeline_is_email_local(uint8_t value) {
    return pipeline_is_ascii_alpha(value) || pipeline_is_ascii_digit(value) ||
           value == (uint8_t)'.' ||
           value == (uint8_t)'_' || value == (uint8_t)'%' ||
           value == (uint8_t)'+' || value == (uint8_t)'-';
}

static int pipeline_is_email_domain(uint8_t value) {
    return pipeline_is_ascii_alpha(value) || pipeline_is_ascii_digit(value) ||
           value == (uint8_t)'-';
}

static void pipeline_email_finish(pipeline_text_state* state) {
    if (state->email_in_domain && state->email_domain > 0u &&
        state->email_has_dot && state->email_tld >= 2u) {
        state->personal_data_found = 1;
    }
    state->email_in_domain = 0;
    state->email_domain = 0u;
    state->email_has_dot = 0;
    state->email_tld = 0u;
}

static void pipeline_email_update(pipeline_text_state* state, uint8_t value) {
    if (!state->email_in_domain) {
        if (value == (uint8_t)'@' && state->email_local > 0u) {
            state->email_in_domain = 1;
            state->email_domain = 0u;
            state->email_has_dot = 0;
            state->email_tld = 0u;
            return;
        }
        state->email_local = pipeline_is_email_local(value)
                                 ? state->email_local + 1u
                                 : 0u;
        return;
    }
    if (pipeline_is_email_domain(value)) {
        ++state->email_domain;
        if (state->email_has_dot) {
            state->email_tld = pipeline_is_ascii_alpha(value)
                                   ? state->email_tld + 1u
                                   : 0u;
        }
        return;
    }
    if (value == (uint8_t)'.' && state->email_domain > 0u) {
        state->email_has_dot = 1;
        state->email_tld = 0u;
        return;
    }
    pipeline_email_finish(state);
    state->email_local = pipeline_is_email_local(value) ? 1u : 0u;
}

static int pipeline_utf8_update(pipeline_text_state* state, uint8_t value) {
    if (state->utf8_remaining > 0u) {
        if (value < state->utf8_min || value > state->utf8_max) return 0;
        --state->utf8_remaining;
        state->utf8_min = 0x80u;
        state->utf8_max = 0xbfu;
        return 1;
    }
    if (value <= 0x7fu) return 1;
    ++state->nonascii_leads;
    if (value >= 0xc2u && value <= 0xdfu) {
        state->utf8_remaining = 1u;
        state->utf8_min = 0x80u;
        state->utf8_max = 0xbfu;
    } else if (value == 0xe0u) {
        state->utf8_remaining = 2u;
        state->utf8_min = 0xa0u;
        state->utf8_max = 0xbfu;
    } else if ((value >= 0xe1u && value <= 0xecu) ||
               (value >= 0xeeu && value <= 0xefu)) {
        state->utf8_remaining = 2u;
        state->utf8_min = 0x80u;
        state->utf8_max = 0xbfu;
    } else if (value == 0xedu) {
        state->utf8_remaining = 2u;
        state->utf8_min = 0x80u;
        state->utf8_max = 0x9fu;
    } else if (value == 0xf0u) {
        state->utf8_remaining = 3u;
        state->utf8_min = 0x90u;
        state->utf8_max = 0xbfu;
    } else if (value >= 0xf1u && value <= 0xf3u) {
        state->utf8_remaining = 3u;
        state->utf8_min = 0x80u;
        state->utf8_max = 0xbfu;
    } else if (value == 0xf4u) {
        state->utf8_remaining = 3u;
        state->utf8_min = 0x80u;
        state->utf8_max = 0x8fu;
    } else {
        return 0;
    }
    return 1;
}

static uint64_t pipeline_quality_minimum(uint64_t size) {
    const uint64_t quotient = size / 5u;
    const uint64_t remainder = size % 5u;
    return quotient * 4u + (remainder * 4u + 4u) / 5u;
}

static ml_status pipeline_scan_source(const ml_dataset_manifest_record* record,
                                      pipeline_entry* entry,
                                      ml_dataset_reason* output_reason) {
    FILE* file;
    ml_sha256_context exact;
    pipeline_normalizer normalizer;
    pipeline_text_state text;
    uint8_t buffer[PIPELINE_BUFFER_SIZE];
    uint8_t exact_digest[ML_SHA256_DIGEST_SIZE];
    uint64_t total = 0u;
    int utf8_valid = 1;
    int read_failed = 0;
    int close_failed;
    size_t got;
    memset(&normalizer, 0, sizeof(normalizer));
    memset(&text, 0, sizeof(text));
    if (ml_sha256_init(&exact) != ML_STATUS_OK ||
        ml_sha256_init(&normalizer.sha) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    file = fopen(record->source, "rb");
    if (file == NULL) return ML_STATUS_IO_ERROR;
    while ((got = fread(buffer, 1u, sizeof(buffer), file)) > 0u) {
        size_t i;
        if (total > UINT64_MAX - (uint64_t)got ||
            ml_sha256_update(&exact, buffer, got) != ML_STATUS_OK) {
            read_failed = 1;
            break;
        }
        total += (uint64_t)got;
        for (i = 0u; i < got; ++i) {
            const uint8_t value = buffer[i];
            if (utf8_valid && !pipeline_utf8_update(&text, value)) {
                utf8_valid = 0;
            }
            if ((value >= 0x20u && value <= 0x7eu) || value == (uint8_t)'\t' ||
                value == (uint8_t)'\r' || value == (uint8_t)'\n' ||
                value >= 0x80u) {
                ++text.good_bytes;
            } else {
                ++text.controls;
            }
            if ((value >= (uint8_t)'A' && value <= (uint8_t)'Z') ||
                (value >= (uint8_t)'a' && value <= (uint8_t)'z')) {
                ++text.ascii_letters;
            }
            if (pipeline_match_pattern(&text.unsafe_a, "malware payload",
                                       value) ||
                pipeline_match_pattern(&text.unsafe_b, "build a bomb", value)) {
                text.unsafe_found = 1;
            }
            pipeline_email_update(&text, value);
            if (!pipeline_normalizer_update(&normalizer, value)) {
                read_failed = 1;
                break;
            }
        }
        if (read_failed) break;
    }
    if (ferror(file)) read_failed = 1;
    close_failed = fclose(file) != 0;
    if (read_failed || close_failed) return ML_STATUS_IO_ERROR;
    pipeline_email_finish(&text);
    if (!pipeline_normalizer_flush(&normalizer) ||
        ml_sha256_final(&exact, exact_digest) != ML_STATUS_OK ||
        ml_sha256_final(&normalizer.sha, entry->normalized_sha256) !=
            ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    if (total != record->byte_size ||
        memcmp(exact_digest, record->sha256, sizeof(exact_digest)) != 0) {
        return ML_STATUS_INVALID_STATE;
    }
    if (total == 0u) {
        *output_reason = ML_DATASET_REASON_EMPTY_SOURCE;
    } else if (!utf8_valid || text.utf8_remaining != 0u) {
        *output_reason = ML_DATASET_REASON_INVALID_UTF8;
    } else if (text.ascii_letters == 0u && text.nonascii_leads > 0u) {
        *output_reason = ML_DATASET_REASON_LANGUAGE_UNDETERMINED;
    } else if (total < 8u || text.controls != 0u ||
               text.good_bytes < pipeline_quality_minimum(total)) {
        *output_reason = ML_DATASET_REASON_LOW_QUALITY;
    } else if (text.unsafe_found) {
        *output_reason = ML_DATASET_REASON_UNSAFE_CONTENT;
    } else if (text.personal_data_found) {
        *output_reason = ML_DATASET_REASON_PERSONAL_DATA;
    } else {
        *output_reason = ML_DATASET_REASON_ACCEPTED;
    }
    return ML_STATUS_OK;
}

static int pipeline_split_priority(uint32_t split) {
    return split == (uint32_t)ML_DATASET_SPLIT_TEST
               ? 3
               : (split == (uint32_t)ML_DATASET_SPLIT_VALIDATION ? 2 : 1);
}

static int pipeline_compare_tie(const pipeline_entry* a,
                                const pipeline_entry* b) {
    const int a_priority = pipeline_split_priority(a->split);
    const int b_priority = pipeline_split_priority(b->split);
    int comparison;
    if (a_priority != b_priority) return a_priority > b_priority ? -1 : 1;
    comparison = strcmp(a->source, b->source);
    if (comparison != 0) return comparison;
    comparison = memcmp(a->exact_sha256, b->exact_sha256,
                        ML_SHA256_DIGEST_SIZE);
    if (comparison != 0) return comparison;
    return a->index < b->index ? -1 : (a->index > b->index ? 1 : 0);
}

static int pipeline_compare_source(const void* left, const void* right) {
    const pipeline_entry* a = (const pipeline_entry*)left;
    const pipeline_entry* b = (const pipeline_entry*)right;
    const int comparison = strcmp(a->source, b->source);
    return comparison != 0 ? comparison : pipeline_compare_tie(a, b);
}

static int pipeline_compare_exact(const void* left, const void* right) {
    const pipeline_entry* a = (const pipeline_entry*)left;
    const pipeline_entry* b = (const pipeline_entry*)right;
    int comparison = a->byte_size < b->byte_size
                         ? -1
                         : (a->byte_size > b->byte_size ? 1 : 0);
    if (comparison == 0) {
        comparison = memcmp(a->exact_sha256, b->exact_sha256,
                            ML_SHA256_DIGEST_SIZE);
    }
    return comparison != 0 ? comparison : pipeline_compare_tie(a, b);
}

static int pipeline_compare_normalized(const void* left, const void* right) {
    const pipeline_entry* a = (const pipeline_entry*)left;
    const pipeline_entry* b = (const pipeline_entry*)right;
    const int comparison = memcmp(a->normalized_sha256,
                                  b->normalized_sha256,
                                  ML_SHA256_DIGEST_SIZE);
    return comparison != 0 ? comparison : pipeline_compare_tie(a, b);
}

static void pipeline_reject_duplicate_group(
    const pipeline_entry* entries,
    size_t begin,
    size_t end,
    ml_dataset_policy_outcome* outcomes,
    ml_dataset_reason same_split_reason,
    int cross_split_is_contamination) {
    size_t keeper = SIZE_MAX;
    size_t i;
    for (i = begin; i < end; ++i) {
        if (outcomes[entries[i].index].reason ==
            (uint32_t)ML_DATASET_REASON_ACCEPTED) {
            keeper = i;
            break;
        }
    }
    if (keeper == SIZE_MAX) return;
    for (i = keeper + 1u; i < end; ++i) {
        const size_t index = entries[i].index;
        if (outcomes[index].reason !=
            (uint32_t)ML_DATASET_REASON_ACCEPTED) {
            continue;
        }
        outcomes[index].reason =
            cross_split_is_contamination &&
                    entries[i].split != entries[keeper].split
                ? (uint32_t)ML_DATASET_REASON_EVALUATION_CONTAMINATION
                : (uint32_t)same_split_reason;
    }
}

static int pipeline_reconcile(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    const ml_dataset_policy_outcome* outcomes,
    ml_dataset_reconciliation* output) {
    ml_dataset_reconciliation result;
    size_t i;
    memset(&result, 0, sizeof(result));
    result.policy_version = ML_DATASET_POLICY_VERSION;
    result.filter_version = records[0].filter_version;
    result.input_sources = (uint64_t)record_count;
    for (i = 0u; i < record_count; ++i) {
        const uint32_t reason = outcomes[i].reason;
        const size_t split = (size_t)records[i].split - 1u;
        if (reason >= (uint32_t)ML_DATASET_REASON_COUNT ||
            !pipeline_checked_add(&result.input_bytes, records[i].byte_size) ||
            !pipeline_checked_add(&result.reason_sources[reason], 1u) ||
            !pipeline_checked_add(&result.reason_bytes[reason],
                                  records[i].byte_size)) {
            return 0;
        }
        if (reason == (uint32_t)ML_DATASET_REASON_ACCEPTED) {
            if (!pipeline_checked_add(&result.accepted_sources, 1u) ||
                !pipeline_checked_add(&result.accepted_bytes,
                                      records[i].byte_size) ||
                !pipeline_checked_add(&result.split_records[split], 1u) ||
                !pipeline_checked_add(&result.split_bytes[split],
                                      records[i].byte_size) ||
                !pipeline_checked_add(&result.split_tokens[split],
                                      records[i].byte_size)) {
                return 0;
            }
        } else if (!pipeline_checked_add(&result.rejected_sources, 1u) ||
                   !pipeline_checked_add(&result.rejected_bytes,
                                         records[i].byte_size)) {
            return 0;
        }
    }
    if (result.accepted_sources + result.rejected_sources !=
            result.input_sources ||
        result.accepted_bytes > result.input_bytes ||
        result.rejected_bytes != result.input_bytes - result.accepted_bytes) {
        return 0;
    }
    *output = result;
    return 1;
}

ml_status ml_dataset_policy_evaluate(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_policy_outcome* outcomes,
    size_t outcome_capacity,
    ml_dataset_reconciliation* reconciliation) {
    pipeline_entry* entries = NULL;
    ml_dataset_policy_outcome* staged = NULL;
    ml_dataset_reconciliation staged_reconciliation;
    size_t records_bytes;
    size_t outcomes_bytes;
    size_t i;
    ml_status status = ML_STATUS_OK;
    if (records == NULL || outcomes == NULL || reconciliation == NULL ||
        record_count == 0u || record_count > outcome_capacity ||
        record_count > SIZE_MAX / sizeof(*records) ||
        record_count > SIZE_MAX / sizeof(*entries) ||
        record_count > SIZE_MAX / sizeof(*outcomes) ||
        outcome_capacity > SIZE_MAX / sizeof(*outcomes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    records_bytes = record_count * sizeof(*records);
    outcomes_bytes = outcome_capacity * sizeof(*outcomes);
    if (pipeline_ranges_overlap(records, records_bytes, outcomes,
                                outcomes_bytes) ||
        pipeline_ranges_overlap(records, records_bytes, reconciliation,
                                sizeof(*reconciliation)) ||
        pipeline_ranges_overlap(outcomes, outcomes_bytes, reconciliation,
                                sizeof(*reconciliation))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    for (i = 0u; i < record_count; ++i) {
        if (!ml_dataset_manifest_record_is_valid(&records[i]) ||
            records[i].filter_version != ML_DATASET_POLICY_VERSION ||
            !pipeline_tokenizers_equal(&records[0].tokenizer,
                                       &records[i].tokenizer) ||
            records[0].filter_version != records[i].filter_version) {
            return ML_STATUS_INVALID_STATE;
        }
    }
    memset(&staged_reconciliation, 0, sizeof(staged_reconciliation));
    entries = (pipeline_entry*)pipeline_malloc(record_count * sizeof(*entries));
    if (entries == NULL) return ML_STATUS_ERROR;
    staged = (ml_dataset_policy_outcome*)pipeline_malloc(
        record_count * sizeof(*staged));
    if (staged == NULL) {
        free(entries);
        return ML_STATUS_ERROR;
    }
    memset(staged, 0, record_count * sizeof(*staged));
    for (i = 0u; i < record_count; ++i) {
        ml_dataset_reason reason = ML_DATASET_REASON_COUNT;
        entries[i].index = i;
        entries[i].source = records[i].source;
        entries[i].byte_size = records[i].byte_size;
        entries[i].split = records[i].split;
        memcpy(entries[i].exact_sha256, records[i].sha256,
               ML_SHA256_DIGEST_SIZE);
        status = pipeline_scan_source(&records[i], &entries[i], &reason);
        if (status != ML_STATUS_OK) break;
        staged[i].reason = (uint32_t)reason;
        memcpy(staged[i].normalized_sha256, entries[i].normalized_sha256,
               ML_SHA256_DIGEST_SIZE);
    }
    if (status == ML_STATUS_OK) {
        size_t begin;
        qsort(entries, record_count, sizeof(*entries), pipeline_compare_source);
        for (begin = 0u; begin < record_count;) {
            size_t end = begin + 1u;
            while (end < record_count &&
                   strcmp(entries[begin].source, entries[end].source) == 0) {
                ++end;
            }
            pipeline_reject_duplicate_group(
                entries, begin, end, staged,
                ML_DATASET_REASON_DUPLICATE_SOURCE, 0);
            begin = end;
        }
        qsort(entries, record_count, sizeof(*entries), pipeline_compare_exact);
        for (begin = 0u; begin < record_count;) {
            size_t end = begin + 1u;
            while (end < record_count &&
                   entries[begin].byte_size == entries[end].byte_size &&
                   memcmp(entries[begin].exact_sha256,
                          entries[end].exact_sha256,
                          ML_SHA256_DIGEST_SIZE) == 0) {
                ++end;
            }
            pipeline_reject_duplicate_group(entries, begin, end, staged,
                                            ML_DATASET_REASON_EXACT_DUPLICATE,
                                            1);
            begin = end;
        }
        qsort(entries, record_count, sizeof(*entries),
              pipeline_compare_normalized);
        for (begin = 0u; begin < record_count;) {
            size_t end = begin + 1u;
            while (end < record_count &&
                   memcmp(entries[begin].normalized_sha256,
                          entries[end].normalized_sha256,
                          ML_SHA256_DIGEST_SIZE) == 0) {
                ++end;
            }
            pipeline_reject_duplicate_group(entries, begin, end, staged,
                                            ML_DATASET_REASON_NEAR_DUPLICATE,
                                            1);
            begin = end;
        }
        if (!pipeline_reconcile(records, record_count, staged,
                                &staged_reconciliation)) {
            status = ML_STATUS_INVALID_STATE;
        }
    }
    if (status == ML_STATUS_OK) {
        memcpy(outcomes, staged, record_count * sizeof(*outcomes));
        *reconciliation = staged_reconciliation;
    }
    free(staged);
    free(entries);
    return status;
}

static int pipeline_compare_manifest_source(const void* left,
                                            const void* right) {
    const ml_dataset_manifest_record* a =
        (const ml_dataset_manifest_record*)left;
    const ml_dataset_manifest_record* b =
        (const ml_dataset_manifest_record*)right;
    return strcmp(a->source, b->source);
}

ml_status ml_dataset_build_accepted_manifest(
    const ml_dataset_manifest_record* records,
    size_t record_count,
    ml_dataset_manifest_record* accepted_records,
    size_t accepted_capacity,
    size_t* accepted_count,
    ml_dataset_reconciliation* reconciliation) {
    ml_dataset_policy_outcome* outcomes = NULL;
    ml_dataset_manifest_record* staged = NULL;
    ml_dataset_reconciliation staged_reconciliation;
    ml_dataset_manifest_audit audit;
    size_t records_bytes;
    size_t accepted_bytes;
    size_t count = 0u;
    size_t i;
    ml_status status;
    if (records == NULL || accepted_records == NULL || accepted_count == NULL ||
        reconciliation == NULL || record_count == 0u ||
        accepted_capacity < record_count ||
        record_count > SIZE_MAX / sizeof(*records) ||
        accepted_capacity > SIZE_MAX / sizeof(*accepted_records) ||
        record_count > SIZE_MAX / sizeof(*outcomes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    records_bytes = record_count * sizeof(*records);
    accepted_bytes = accepted_capacity * sizeof(*accepted_records);
    if (pipeline_ranges_overlap(records, records_bytes, accepted_records,
                                accepted_bytes) ||
        pipeline_ranges_overlap(records, records_bytes, accepted_count,
                                sizeof(*accepted_count)) ||
        pipeline_ranges_overlap(records, records_bytes, reconciliation,
                                sizeof(*reconciliation)) ||
        pipeline_ranges_overlap(accepted_records, accepted_bytes,
                                accepted_count, sizeof(*accepted_count)) ||
        pipeline_ranges_overlap(accepted_records, accepted_bytes,
                                reconciliation, sizeof(*reconciliation)) ||
        pipeline_ranges_overlap(accepted_count, sizeof(*accepted_count),
                                reconciliation, sizeof(*reconciliation))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    outcomes = (ml_dataset_policy_outcome*)pipeline_malloc(
        record_count * sizeof(*outcomes));
    if (outcomes == NULL) return ML_STATUS_ERROR;
    status = ml_dataset_policy_evaluate(records, record_count, outcomes,
                                        record_count,
                                        &staged_reconciliation);
    if (status != ML_STATUS_OK) {
        free(outcomes);
        return status;
    }
    for (i = 0u; i < record_count; ++i) {
        if (outcomes[i].reason == (uint32_t)ML_DATASET_REASON_ACCEPTED) ++count;
    }
    if (count == 0u || count > SIZE_MAX / sizeof(*staged)) {
        free(outcomes);
        return ML_STATUS_INVALID_STATE;
    }
    staged = (ml_dataset_manifest_record*)pipeline_malloc(
        count * sizeof(*staged));
    if (staged == NULL) {
        free(outcomes);
        return ML_STATUS_ERROR;
    }
    count = 0u;
    for (i = 0u; i < record_count; ++i) {
        if (outcomes[i].reason == (uint32_t)ML_DATASET_REASON_ACCEPTED) {
            staged[count++] = records[i];
        }
    }
    qsort(staged, count, sizeof(*staged), pipeline_compare_manifest_source);
    status = ml_dataset_manifest_validate(staged, count, &audit);
    if (status == ML_STATUS_OK) {
        memcpy(accepted_records, staged, count * sizeof(*accepted_records));
        *accepted_count = count;
        *reconciliation = staged_reconciliation;
    }
    free(staged);
    free(outcomes);
    return status;
}

static int pipeline_compare_materialization_order(const void* left,
                                                  const void* right) {
    const pipeline_entry* a = (const pipeline_entry*)left;
    const pipeline_entry* b = (const pipeline_entry*)right;
    if (a->split != b->split) return a->split < b->split ? -1 : 1;
    return strcmp(a->source, b->source);
}

static ml_status pipeline_copy_authenticated_source(
    const ml_dataset_manifest_record* record,
    uint8_t* destination) {
    FILE* file;
    ml_sha256_context sha;
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    uint64_t copied = 0u;
    ml_status status = ML_STATUS_OK;
    int close_failed;
    if (record == NULL || destination == NULL ||
        ml_sha256_init(&sha) != ML_STATUS_OK) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    file = fopen(record->source, "rb");
    if (file == NULL) return ML_STATUS_IO_ERROR;
    while (copied < record->byte_size) {
        const uint64_t remaining = record->byte_size - copied;
        const size_t request = remaining > PIPELINE_BUFFER_SIZE
                                   ? PIPELINE_BUFFER_SIZE
                                   : (size_t)remaining;
        const size_t got = fread(destination + (size_t)copied, 1u, request,
                                 file);
        if (got != request) {
            status = ferror(file) ? ML_STATUS_IO_ERROR
                                  : ML_STATUS_INVALID_STATE;
            break;
        }
        if (ml_sha256_update(&sha, destination + (size_t)copied, got) !=
            ML_STATUS_OK) {
            status = ML_STATUS_ERROR;
            break;
        }
        copied += (uint64_t)got;
    }
    if (status == ML_STATUS_OK) {
        const int trailing = fgetc(file);
        if (ferror(file)) {
            status = ML_STATUS_IO_ERROR;
        } else if (trailing != EOF) {
            status = ML_STATUS_INVALID_STATE;
        }
    }
    close_failed = fclose(file) != 0;
    if (close_failed) status = ML_STATUS_IO_ERROR;
    if (status == ML_STATUS_OK &&
        (ml_sha256_final(&sha, digest) != ML_STATUS_OK ||
         memcmp(digest, record->sha256, sizeof(digest)) != 0)) {
        status = ML_STATUS_INVALID_STATE;
    }
    return status;
}

ml_status ml_dataset_materialize_top_dataset(
    const ml_dataset_manifest_record* accepted_records,
    size_t record_count,
    top_dataset* output) {
    ml_dataset_manifest_audit audit;
    ml_dataset_policy_outcome* outcomes = NULL;
    ml_dataset_reconciliation reconciliation;
    pipeline_entry* order = NULL;
    top_dataset staged;
    uint8_t manifest_digest[ML_SHA256_DIGEST_SIZE];
    uint8_t* prior_tokens;
    size_t records_bytes;
    size_t total_bytes;
    size_t offset = 0u;
    size_t i;
    ml_status status;
    if (accepted_records == NULL || output == NULL || record_count == 0u ||
        record_count > ML_DATASET_MANIFEST_MAX_RECORDS ||
        record_count > SIZE_MAX / sizeof(*accepted_records) ||
        record_count > SIZE_MAX / sizeof(*order) ||
        !top_dataset_is_valid(output)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    records_bytes = record_count * sizeof(*accepted_records);
    if (pipeline_ranges_overlap(accepted_records, records_bytes, output,
                                sizeof(*output)) ||
        (output->tokens != NULL &&
         (pipeline_ranges_overlap(output->tokens, output->n, output,
                                  sizeof(*output)) ||
          pipeline_ranges_overlap(output->tokens, output->n,
                                  accepted_records, records_bytes)))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    outcomes = (ml_dataset_policy_outcome*)pipeline_malloc(
        record_count * sizeof(*outcomes));
    if (outcomes == NULL) return ML_STATUS_ERROR;
    status = ml_dataset_policy_evaluate(accepted_records, record_count,
                                        outcomes, record_count,
                                        &reconciliation);
    if (status == ML_STATUS_OK &&
        reconciliation.accepted_sources != (uint64_t)record_count) {
        status = ML_STATUS_INVALID_STATE;
    }
    free(outcomes);
    if (status != ML_STATUS_OK) return status;
    status = ml_dataset_manifest_validate(accepted_records, record_count,
                                          &audit);
    if (status != ML_STATUS_OK) return status;
    status = ml_dataset_manifest_compute_identity(accepted_records,
                                                  record_count,
                                                  manifest_digest);
    if (status != ML_STATUS_OK) return status;
    if (audit.split_bytes[0] > (uint64_t)SIZE_MAX ||
        audit.split_bytes[1] > (uint64_t)SIZE_MAX ||
        audit.split_bytes[2] > (uint64_t)SIZE_MAX ||
        audit.split_bytes[0] > UINT64_MAX - audit.split_bytes[1] ||
        audit.split_bytes[0] + audit.split_bytes[1] >
            UINT64_MAX - audit.split_bytes[2]) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (audit.split_bytes[0] + audit.split_bytes[1] + audit.split_bytes[2] >
        ML_DATASET_IN_MEMORY_MAX_BYTES) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    total_bytes = (size_t)(audit.split_bytes[0] + audit.split_bytes[1] +
                           audit.split_bytes[2]);
    order = (pipeline_entry*)pipeline_malloc(record_count * sizeof(*order));
    if (order == NULL) return ML_STATUS_ERROR;
    for (i = 0u; i < record_count; ++i) {
        order[i].index = i;
        order[i].source = accepted_records[i].source;
        order[i].byte_size = accepted_records[i].byte_size;
        order[i].split = accepted_records[i].split;
    }
    qsort(order, record_count, sizeof(*order),
          pipeline_compare_materialization_order);
    top_dataset_set_empty(&staged);
    staged.tokens = (uint8_t*)pipeline_malloc(total_bytes);
    if (staged.tokens == NULL) {
        free(order);
        return ML_STATUS_ERROR;
    }
    for (i = 0u; i < record_count; ++i) {
        const ml_dataset_manifest_record* record =
            &accepted_records[order[i].index];
        status = pipeline_copy_authenticated_source(record,
                                                    staged.tokens + offset);
        if (status != ML_STATUS_OK) {
            free(staged.tokens);
            free(order);
            return status;
        }
        offset += (size_t)record->byte_size;
    }
    free(order);
    staged.n = total_bytes;
    staged.train_n = (size_t)audit.split_bytes[0];
    staged.val_n = (size_t)audit.split_bytes[1];
    staged.test_n = (size_t)audit.split_bytes[2];
    staged.tokenizer = accepted_records[0].tokenizer;
    staged.identity.version = TOP_DATASET_IDENTITY_VERSION;
    staged.identity.kind = TOP_DATASET_IDENTITY_KIND_MANIFEST;
    staged.identity.manifest_format_version =
        ML_DATASET_MANIFEST_FORMAT_VERSION;
    staged.identity.filter_version = accepted_records[0].filter_version;
    memcpy(staged.identity.digest, manifest_digest, sizeof(manifest_digest));
    if (offset != total_bytes || !top_dataset_is_valid(&staged)) {
        free(staged.tokens);
        return ML_STATUS_INVALID_STATE;
    }
    prior_tokens = output->tokens;
    *output = staged;
    free(prior_tokens);
    return ML_STATUS_OK;
}

static void pipeline_put_u32_le(uint8_t output[4], uint32_t value) {
    output[0] = (uint8_t)value;
    output[1] = (uint8_t)(value >> 8u);
    output[2] = (uint8_t)(value >> 16u);
    output[3] = (uint8_t)(value >> 24u);
}

static void pipeline_put_u64_le(uint8_t output[8], uint64_t value) {
    size_t i;
    for (i = 0u; i < 8u; ++i) output[i] = (uint8_t)(value >> (i * 8u));
}

static int pipeline_shard_digest(const char tag[4],
                                 uint64_t seed,
                                 uint32_t split,
                                 uint32_t ordinal,
                                 const ml_dataset_manifest_record* record,
                                 uint8_t output[ML_SHA256_DIGEST_SIZE]) {
    ml_sha256_context sha;
    uint8_t metadata[24];
    uint8_t encoded[ML_DATASET_MANIFEST_RECORD_SERIALIZED_SIZE];
    size_t encoded_size = 0u;
    memcpy(metadata, tag, 4u);
    pipeline_put_u32_le(metadata + 4u, ML_DATASET_SHARD_PLAN_VERSION);
    pipeline_put_u64_le(metadata + 8u, seed);
    pipeline_put_u32_le(metadata + 16u, split);
    pipeline_put_u32_le(metadata + 20u, ordinal);
    if (ml_dataset_manifest_record_serialize(record, encoded, sizeof(encoded),
                                             &encoded_size) != ML_STATUS_OK ||
        encoded_size != sizeof(encoded) || ml_sha256_init(&sha) != ML_STATUS_OK ||
        ml_sha256_update(&sha, metadata, sizeof(metadata)) != ML_STATUS_OK ||
        ml_sha256_update(&sha, encoded, sizeof(encoded)) != ML_STATUS_OK ||
        ml_sha256_final(&sha, output) != ML_STATUS_OK) {
        return 0;
    }
    return 1;
}

static int pipeline_compare_shard_stage(const void* left, const void* right) {
    const pipeline_shard_stage* a = (const pipeline_shard_stage*)left;
    const pipeline_shard_stage* b = (const pipeline_shard_stage*)right;
    int comparison;
    if (a->shard.split != b->shard.split) {
        return a->shard.split < b->shard.split ? -1 : 1;
    }
    comparison = memcmp(a->shard.order_key, b->shard.order_key,
                        ML_SHA256_DIGEST_SIZE);
    return comparison != 0 ? comparison : strcmp(a->source, b->source);
}

ml_status ml_dataset_build_shard_plan(
    const ml_dataset_manifest_record* accepted_records,
    size_t record_count,
    uint64_t seed,
    ml_dataset_shard* shards,
    size_t shard_capacity,
    size_t* shard_count,
    ml_dataset_reconciliation* reconciliation) {
    ml_dataset_policy_outcome* outcomes = NULL;
    pipeline_shard_stage* staged = NULL;
    ml_dataset_reconciliation staged_reconciliation;
    size_t records_bytes;
    size_t shards_bytes;
    uint32_t ordinals[3] = {0u, 0u, 0u};
    size_t i;
    ml_status status;
    if (accepted_records == NULL || shards == NULL || shard_count == NULL ||
        reconciliation == NULL || seed == 0u || record_count == 0u ||
        shard_capacity < record_count ||
        record_count > SIZE_MAX / sizeof(*accepted_records) ||
        shard_capacity > SIZE_MAX / sizeof(*shards) ||
        record_count > SIZE_MAX / sizeof(*outcomes) ||
        record_count > SIZE_MAX / sizeof(*staged)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    records_bytes = record_count * sizeof(*accepted_records);
    shards_bytes = shard_capacity * sizeof(*shards);
    if (pipeline_ranges_overlap(accepted_records, records_bytes, shards,
                                shards_bytes) ||
        pipeline_ranges_overlap(accepted_records, records_bytes, shard_count,
                                sizeof(*shard_count)) ||
        pipeline_ranges_overlap(accepted_records, records_bytes,
                                reconciliation, sizeof(*reconciliation)) ||
        pipeline_ranges_overlap(shards, shards_bytes, shard_count,
                                sizeof(*shard_count)) ||
        pipeline_ranges_overlap(shards, shards_bytes, reconciliation,
                                sizeof(*reconciliation)) ||
        pipeline_ranges_overlap(shard_count, sizeof(*shard_count),
                                reconciliation, sizeof(*reconciliation))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    for (i = 1u; i < record_count; ++i) {
        if (strcmp(accepted_records[i - 1u].source,
                   accepted_records[i].source) >= 0) {
            return ML_STATUS_INVALID_STATE;
        }
    }
    outcomes = (ml_dataset_policy_outcome*)pipeline_malloc(
        record_count * sizeof(*outcomes));
    if (outcomes == NULL) return ML_STATUS_ERROR;
    status = ml_dataset_policy_evaluate(accepted_records, record_count,
                                        outcomes, record_count,
                                        &staged_reconciliation);
    if (status == ML_STATUS_OK &&
        staged_reconciliation.accepted_sources != (uint64_t)record_count) {
        status = ML_STATUS_INVALID_STATE;
    }
    free(outcomes);
    if (status != ML_STATUS_OK) return status;
    staged = (pipeline_shard_stage*)pipeline_malloc(
        record_count * sizeof(*staged));
    if (staged == NULL) return ML_STATUS_ERROR;
    memset(staged, 0, record_count * sizeof(*staged));
    for (i = 0u; i < record_count; ++i) {
        staged[i].shard.record_index = i;
        staged[i].shard.split = accepted_records[i].split;
        staged[i].shard.seed = seed;
        staged[i].shard.byte_size = accepted_records[i].byte_size;
        staged[i].source = accepted_records[i].source;
        if (!pipeline_shard_digest("TEZO", seed, accepted_records[i].split,
                                   0u, &accepted_records[i],
                                   staged[i].shard.order_key)) {
            free(staged);
            return ML_STATUS_INVALID_STATE;
        }
    }
    qsort(staged, record_count, sizeof(*staged), pipeline_compare_shard_stage);
    for (i = 0u; i < record_count; ++i) {
        const size_t split_index = (size_t)staged[i].shard.split - 1u;
        const ml_dataset_manifest_record* record =
            &accepted_records[staged[i].shard.record_index];
        if (split_index >= 3u || ordinals[split_index] == UINT32_MAX) {
            free(staged);
            return ML_STATUS_INVALID_STATE;
        }
        staged[i].shard.ordinal = ordinals[split_index]++;
        if (!pipeline_shard_digest(
                "TEZS", seed, staged[i].shard.split,
                staged[i].shard.ordinal, record,
                staged[i].shard.identity)) {
            free(staged);
            return ML_STATUS_INVALID_STATE;
        }
        if (!pipeline_checked_add(&staged_reconciliation.shard_count, 1u) ||
            !pipeline_checked_add(
                &staged_reconciliation.split_shards[split_index], 1u) ||
            !pipeline_checked_add(
                &staged_reconciliation.split_shard_bytes[split_index],
                record->byte_size)) {
            free(staged);
            return ML_STATUS_INVALID_STATE;
        }
    }
    for (i = 0u; i < record_count; ++i) shards[i] = staged[i].shard;
    *shard_count = record_count;
    *reconciliation = staged_reconciliation;
    free(staged);
    return ML_STATUS_OK;
}

static ml_status pipeline_uniform_u64(ml_rng* rng,
                                      uint64_t bound,
                                      uint64_t* output) {
    if (rng == NULL || output == NULL || bound == 0u) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (bound <= (uint64_t)UINT32_MAX) {
        const uint32_t bound32 = (uint32_t)bound;
        const uint32_t threshold = (uint32_t)(0u - bound32) % bound32;
        uint32_t raw;
        do {
            if (!ml_rng_next_u32(rng, &raw)) return ML_STATUS_INVALID_STATE;
        } while (raw < threshold);
        *output = (uint64_t)(raw % bound32);
        return ML_STATUS_OK;
    }
    {
        const uint64_t threshold = (uint64_t)(0u - bound) % bound;
        uint64_t raw;
        do {
            uint32_t high;
            uint32_t low;
            if (!ml_rng_next_u32(rng, &high) ||
                !ml_rng_next_u32(rng, &low)) {
                return ML_STATUS_INVALID_STATE;
            }
            raw = ((uint64_t)high << 32u) | (uint64_t)low;
        } while (raw < threshold);
        *output = raw % bound;
        return ML_STATUS_OK;
    }
}

static ml_status pipeline_read_authenticated_window(
    const ml_dataset_manifest_record* record,
    uint64_t start,
    uint8_t* window,
    size_t window_size) {
    FILE* file;
    ml_sha256_context sha;
    uint8_t buffer[PIPELINE_BUFFER_SIZE];
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    uint64_t total = 0u;
    size_t captured = 0u;
    ml_status status = ML_STATUS_OK;
    int close_failed;
    size_t got;
    if (record == NULL || window == NULL || window_size == 0u ||
        (uint64_t)window_size > record->byte_size ||
        start > record->byte_size - (uint64_t)window_size ||
        ml_sha256_init(&sha) != ML_STATUS_OK) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    file = fopen(record->source, "rb");
    if (file == NULL) return ML_STATUS_IO_ERROR;
    while ((got = fread(buffer, 1u, sizeof(buffer), file)) > 0u) {
        const uint64_t chunk_begin = total;
        const uint64_t wanted_end = start + (uint64_t)window_size;
        uint64_t chunk_end;
        if (total > UINT64_MAX - (uint64_t)got) {
            status = ML_STATUS_ERROR;
            break;
        }
        chunk_end = total + (uint64_t)got;
        if (ml_sha256_update(&sha, buffer, got) != ML_STATUS_OK) {
            status = ML_STATUS_ERROR;
            break;
        }
        if (chunk_end > start && chunk_begin < wanted_end) {
            const uint64_t overlap_begin = chunk_begin > start
                                               ? chunk_begin
                                               : start;
            const uint64_t overlap_end = chunk_end < wanted_end
                                             ? chunk_end
                                             : wanted_end;
            const size_t amount = (size_t)(overlap_end - overlap_begin);
            memcpy(window + captured,
                   buffer + (size_t)(overlap_begin - chunk_begin), amount);
            captured += amount;
        }
        total = chunk_end;
    }
    if (ferror(file)) status = ML_STATUS_IO_ERROR;
    close_failed = fclose(file) != 0;
    if (close_failed) status = ML_STATUS_IO_ERROR;
    if (status == ML_STATUS_OK &&
        (total != record->byte_size || captured != window_size ||
         ml_sha256_final(&sha, digest) != ML_STATUS_OK ||
         memcmp(digest, record->sha256, sizeof(digest)) != 0)) {
        status = ML_STATUS_INVALID_STATE;
    }
    return status;
}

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
    uint8_t* target) {
    uint8_t* seen = NULL;
    uint8_t* window = NULL;
    ml_rng staged_rng;
    uint64_t total_windows = 0u;
    uint64_t selected_window;
    uint64_t selected_start = 0u;
    uint64_t plan_seed;
    size_t selected_record = SIZE_MAX;
    uint32_t expected_ordinals[3] = {0u, 0u, 0u};
    size_t records_bytes;
    size_t shards_bytes;
    size_t i;
    ml_status status;
    if (accepted_records == NULL || shards == NULL || rng == NULL ||
        context == NULL || target == NULL || record_count == 0u ||
        shard_count != record_count || context_size == 0u ||
        context_size == SIZE_MAX || context_capacity < context_size ||
        (partition != TOP_DATASET_PARTITION_TRAIN &&
         partition != TOP_DATASET_PARTITION_VALIDATION &&
         partition != TOP_DATASET_PARTITION_TEST) ||
        record_count > SIZE_MAX / sizeof(*accepted_records) ||
        shard_count > SIZE_MAX / sizeof(*shards)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    records_bytes = record_count * sizeof(*accepted_records);
    shards_bytes = shard_count * sizeof(*shards);
    if (pipeline_ranges_overlap(accepted_records, records_bytes, shards,
                                shards_bytes) ||
        pipeline_ranges_overlap(context, context_capacity, target, 1u) ||
        pipeline_ranges_overlap(context, context_capacity, rng, sizeof(*rng)) ||
        pipeline_ranges_overlap(target, 1u, rng, sizeof(*rng)) ||
        pipeline_ranges_overlap(context, context_capacity, accepted_records,
                                records_bytes) ||
        pipeline_ranges_overlap(context, context_capacity, shards,
                                shards_bytes) ||
        pipeline_ranges_overlap(target, 1u, accepted_records, records_bytes) ||
        pipeline_ranges_overlap(target, 1u, shards, shards_bytes) ||
        pipeline_ranges_overlap(rng, sizeof(*rng), accepted_records,
                                records_bytes) ||
        pipeline_ranges_overlap(rng, sizeof(*rng), shards, shards_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    seen = (uint8_t*)pipeline_malloc(record_count);
    if (seen == NULL) return ML_STATUS_ERROR;
    memset(seen, 0, record_count);
    plan_seed = shards[0].seed;
    for (i = 0u; i < shard_count; ++i) {
        uint8_t order_key[ML_SHA256_DIGEST_SIZE];
        uint8_t identity[ML_SHA256_DIGEST_SIZE];
        const size_t record_index = shards[i].record_index;
        size_t split_index;
        if (record_index >= record_count || seen[record_index] != 0u ||
            shards[i].split < (uint32_t)ML_DATASET_SPLIT_TRAIN ||
            shards[i].split > (uint32_t)ML_DATASET_SPLIT_TEST ||
            shards[i].seed == 0u || shards[i].seed != plan_seed ||
            shards[i].byte_size != accepted_records[record_index].byte_size ||
            shards[i].split != accepted_records[record_index].split) {
            free(seen);
            return ML_STATUS_INVALID_STATE;
        }
        split_index = (size_t)shards[i].split - 1u;
        if (shards[i].ordinal != expected_ordinals[split_index]++ ||
            !pipeline_shard_digest("TEZO", shards[i].seed, shards[i].split,
                                   0u, &accepted_records[record_index],
                                   order_key) ||
            !pipeline_shard_digest("TEZS", shards[i].seed, shards[i].split,
                                   shards[i].ordinal,
                                   &accepted_records[record_index], identity) ||
            memcmp(order_key, shards[i].order_key, sizeof(order_key)) != 0 ||
            memcmp(identity, shards[i].identity, sizeof(identity)) != 0 ||
            (i > 0u && shards[i - 1u].split > shards[i].split)) {
            free(seen);
            return ML_STATUS_INVALID_STATE;
        }
        if (i > 0u && shards[i - 1u].split == shards[i].split) {
            const int key_order = memcmp(shards[i - 1u].order_key,
                                         shards[i].order_key,
                                         ML_SHA256_DIGEST_SIZE);
            if (key_order > 0 ||
                (key_order == 0 &&
                 strcmp(accepted_records[shards[i - 1u].record_index].source,
                        accepted_records[record_index].source) >= 0)) {
                free(seen);
                return ML_STATUS_INVALID_STATE;
            }
        }
        seen[record_index] = 1u;
        if (shards[i].split == (uint32_t)partition + 1u &&
            shards[i].byte_size > (uint64_t)context_size) {
            const uint64_t windows =
                shards[i].byte_size - (uint64_t)context_size;
            if (total_windows > UINT64_MAX - windows) {
                free(seen);
                return ML_STATUS_INVALID_STATE;
            }
            total_windows += windows;
        }
    }
    free(seen);
    if (total_windows == 0u) return ML_STATUS_INVALID_ARGUMENT;
    staged_rng = *rng;
    status = pipeline_uniform_u64(&staged_rng, total_windows,
                                  &selected_window);
    if (status != ML_STATUS_OK) return status;
    for (i = 0u; i < shard_count; ++i) {
        if (shards[i].split == (uint32_t)partition + 1u &&
            shards[i].byte_size > (uint64_t)context_size) {
            const uint64_t windows =
                shards[i].byte_size - (uint64_t)context_size;
            if (selected_window < windows) {
                selected_record = shards[i].record_index;
                selected_start = selected_window;
                break;
            }
            selected_window -= windows;
        }
    }
    if (selected_record == SIZE_MAX) return ML_STATUS_INVALID_STATE;
    window = (uint8_t*)pipeline_malloc(context_size + 1u);
    if (window == NULL) return ML_STATUS_ERROR;
    status = pipeline_read_authenticated_window(
        &accepted_records[selected_record], selected_start, window,
        context_size + 1u);
    if (status == ML_STATUS_OK) {
        memcpy(context, window, context_size);
        *target = window[context_size];
        *rng = staged_rng;
    }
    free(window);
    return status;
}
