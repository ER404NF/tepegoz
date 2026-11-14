#include "top_dataset.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int top_dataset_memory_ranges_overlap(const void* a, size_t a_bytes,
                                             const void* b, size_t b_bytes);

void top_dataset_identity_set_empty(top_dataset_identity* identity) {
    if (identity != NULL) memset(identity, 0, sizeof(*identity));
}

int top_dataset_identity_is_valid(const top_dataset_identity* identity) {
    top_dataset_identity empty;
    if (identity == NULL) return 0;
    memset(&empty, 0, sizeof(empty));
    if (memcmp(identity, &empty, sizeof(empty)) == 0) return 1;
    return identity->version == TOP_DATASET_IDENTITY_VERSION &&
           identity->kind == TOP_DATASET_IDENTITY_KIND_MANIFEST &&
           identity->manifest_format_version != 0u &&
           identity->filter_version != 0u;
}

int top_dataset_identity_equal(const top_dataset_identity* a,
                               const top_dataset_identity* b) {
    return a != NULL && b != NULL &&
           memcmp(a, b, sizeof(*a)) == 0;
}

void top_dataset_set_empty(top_dataset* ds) {
    if (ds == NULL) {
        return;
    }

    ds->tokens = NULL;
    ds->n = 0;
    ds->train_n = 0;
    ds->val_n = 0;
    ds->test_n = 0;
    ml_tokenizer_set_empty(&ds->tokenizer);
    top_dataset_identity_set_empty(&ds->identity);
}

int top_dataset_is_valid(const top_dataset* ds) {
    if (ds == NULL) {
        return 0;
    }
    if (ds->tokens == NULL) {
        return ds->n == 0u && ds->train_n == 0u && ds->val_n == 0u &&
               ds->test_n == 0u &&
               ds->tokenizer.version == 0u && ds->tokenizer.kind == 0u &&
               ds->tokenizer.vocab_size == 0u && ds->tokenizer.bos_token == 0u &&
               ds->tokenizer.eos_token == 0u && ds->tokenizer.pad_token == 0u &&
               ds->tokenizer.unk_token == 0u &&
               top_dataset_identity_is_valid(&ds->identity) &&
               ds->identity.version == 0u;
    }
    if (ds->n == 0u || !ml_tokenizer_is_valid(&ds->tokenizer) ||
        !top_dataset_identity_is_valid(&ds->identity)) {
        return 0;
    }
    if (ds->train_n == 0u && ds->val_n == 0u && ds->test_n == 0u) {
        return 1;
    }
    if (ds->train_n == 0u || ds->val_n == 0u || ds->train_n >= ds->n ||
        ds->val_n > ds->n - ds->train_n) {
        return 0;
    }
    return ds->test_n == ds->n - ds->train_n - ds->val_n;
}

ml_status top_dataset_load_bytes(top_dataset* ds, const char* path) {
    FILE* file;
    long file_size;
    size_t bytes_read;
    int close_error;

    if (ds == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (path != NULL &&
        top_dataset_memory_ranges_overlap(ds, sizeof(*ds),
                                          path, strlen(path) + 1u)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    top_dataset_set_empty(ds);

    if (path == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    file = fopen(path, "rb");
    if (file == NULL) {
        top_dataset_set_empty(ds);
        return ML_STATUS_IO_ERROR;
    }

    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        top_dataset_set_empty(ds);
        return ML_STATUS_IO_ERROR;
    }

    file_size = ftell(file);
    if (file_size <= 0) {
        fclose(file);
        top_dataset_set_empty(ds);
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        top_dataset_set_empty(ds);
        return ML_STATUS_IO_ERROR;
    }

    ds->tokens = (uint8_t*)malloc((size_t)file_size);
    if (ds->tokens == NULL) {
        fclose(file);
        top_dataset_set_empty(ds);
        return ML_STATUS_ERROR;
    }

    bytes_read = fread(ds->tokens, 1u, (size_t)file_size, file);
    close_error = fclose(file);

    if (bytes_read != (size_t)file_size || close_error != 0) {
        top_dataset_free(ds);
        return ML_STATUS_IO_ERROR;
    }

    ds->n = (size_t)file_size;
    ds->train_n = 0;
    ds->val_n = 0;
    ds->test_n = 0;
    if (ml_tokenizer_init_byte(&ds->tokenizer) != ML_STATUS_OK) {
        top_dataset_free(ds);
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

void top_dataset_free(top_dataset* ds) {
    if (ds == NULL) {
        return;
    }

    free(ds->tokens);
    top_dataset_set_empty(ds);
}

ml_status top_dataset_split(top_dataset* ds, double train_frac) {
    size_t train_n;

    if (ds == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!top_dataset_is_valid(ds) || ds->tokens == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!isfinite(train_frac) || train_frac <= 0.0 || train_frac >= 1.0) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    train_n = (size_t)((double)ds->n * train_frac);

    if (train_n == 0 || train_n >= ds->n) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ds->train_n = train_n;
    ds->val_n = ds->n - train_n;
    ds->test_n = 0u;

    return ML_STATUS_OK;
}

ml_status top_dataset_split_three(top_dataset* ds,
                                  uint32_t train_weight,
                                  uint32_t validation_weight,
                                  uint32_t test_weight) {
    uint64_t total_weight;
    size_t quotient;
    uint64_t remainder;
    size_t train_n;
    size_t validation_n;
    size_t test_n;

    if (ds == NULL || !top_dataset_is_valid(ds) || ds->tokens == NULL ||
        train_weight == 0u || validation_weight == 0u || test_weight == 0u) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    total_weight = (uint64_t)train_weight + (uint64_t)validation_weight +
                   (uint64_t)test_weight;
    if (total_weight > (uint64_t)UINT32_MAX) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    quotient = ds->n / (size_t)total_weight;
    remainder = (uint64_t)(ds->n % (size_t)total_weight);
    train_n = quotient * (size_t)train_weight +
              (size_t)((remainder * (uint64_t)train_weight) / total_weight);
    validation_n = quotient * (size_t)validation_weight +
                   (size_t)((remainder * (uint64_t)validation_weight) /
                            total_weight);
    test_n = ds->n - train_n - validation_n;

    if (train_n == 0u || validation_n == 0u || test_n == 0u) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ds->train_n = train_n;
    ds->val_n = validation_n;
    ds->test_n = test_n;
    return ML_STATUS_OK;
}

void top_batch_set_empty(top_batch_u8* batch) {
    if (batch == NULL) {
        return;
    }

    batch->x = NULL;
    batch->y = NULL;
    batch->B = 0;
    batch->ctx = 0;
}

ml_status top_batch_alloc(top_batch_u8* batch, int B, int ctx) {
    size_t x_count;

    if (batch == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    top_batch_set_empty(batch);

    if (B <= 0 || ctx <= 0) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if ((size_t)B > ((size_t)-1) / (size_t)ctx) {
        top_batch_set_empty(batch);
        return ML_STATUS_INVALID_ARGUMENT;
    }

    x_count = (size_t)B * (size_t)ctx;

    batch->x = (uint8_t*)malloc(x_count);
    batch->y = (uint8_t*)malloc((size_t)B);

    if (batch->x == NULL || batch->y == NULL) {
        top_batch_free(batch);
        return ML_STATUS_ERROR;
    }

    memset(batch->x, 0, x_count);
    memset(batch->y, 0, (size_t)B);

    batch->B = B;
    batch->ctx = ctx;

    return ML_STATUS_OK;
}

void top_batch_free(top_batch_u8* batch) {
    if (batch == NULL) {
        return;
    }

    free(batch->x);
    free(batch->y);
    top_batch_set_empty(batch);
}

static int top_dataset_memory_ranges_overlap(const void* a, size_t a_bytes,
                                             const void* b, size_t b_bytes) {
    const uintptr_t a_addr = (uintptr_t)a;
    const uintptr_t b_addr = (uintptr_t)b;

    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }

    if (a_addr <= b_addr) {
        return b_addr - a_addr < a_bytes;
    }

    return a_addr - b_addr < b_bytes;
}

typedef struct {
    const void* data;
    size_t bytes;
} top_dataset_memory_range;

static int top_dataset_sampling_storage_is_disjoint(const top_dataset* ds,
                                                     const ml_rng* rng,
                                                     const top_batch_u8* batch,
                                                     size_t x_count) {
    top_dataset_memory_range ranges[6];
    size_t i;
    size_t j;

    ranges[0].data = ds;
    ranges[0].bytes = sizeof(*ds);
    ranges[1].data = rng;
    ranges[1].bytes = sizeof(*rng);
    ranges[2].data = batch;
    ranges[2].bytes = sizeof(*batch);
    ranges[3].data = ds->tokens;
    ranges[3].bytes = ds->n;
    ranges[4].data = batch->x;
    ranges[4].bytes = x_count;
    ranges[5].data = batch->y;
    ranges[5].bytes = (size_t)batch->B;

    for (i = 0u; i < 6u; ++i) {
        for (j = i + 1u; j < 6u; ++j) {
            if (top_dataset_memory_ranges_overlap(ranges[i].data, ranges[i].bytes,
                                                  ranges[j].data, ranges[j].bytes)) {
                return 0;
            }
        }
    }

    return 1;
}

static ml_status top_dataset_uniform_offset(ml_rng* rng,
                                            size_t bound,
                                            size_t* out_offset) {
    if (rng == NULL || out_offset == NULL || bound == 0u) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (bound <= (size_t)UINT32_MAX) {
        const uint32_t bound32 = (uint32_t)bound;
        const uint32_t threshold = (uint32_t)(0u - bound32) % bound32;
        uint32_t raw;

        do {
            if (!ml_rng_next_u32(rng, &raw)) {
                return ML_STATUS_INVALID_STATE;
            }
        } while (raw < threshold);

        *out_offset = (size_t)(raw % bound32);
        return ML_STATUS_OK;
    }

#if SIZE_MAX > UINT32_MAX
    if (bound == (size_t)UINT32_MAX + 1u) {
        uint32_t raw;

        if (!ml_rng_next_u32(rng, &raw)) {
            return ML_STATUS_INVALID_STATE;
        }

        *out_offset = (size_t)raw;
        return ML_STATUS_OK;
    }

    {
        const uint64_t bound64 = (uint64_t)bound;
        const uint64_t threshold = (uint64_t)(0u - bound64) % bound64;
        uint64_t raw64;

        do {
            uint32_t high;
            uint32_t low;

            if (!ml_rng_next_u32(rng, &high) || !ml_rng_next_u32(rng, &low)) {
                return ML_STATUS_INVALID_STATE;
            }

            raw64 = ((uint64_t)high << 32u) | (uint64_t)low;
        } while (raw64 < threshold);

        *out_offset = (size_t)(raw64 % bound64);
        return ML_STATUS_OK;
    }
#else
    return ML_STATUS_INVALID_ARGUMENT;
#endif
}

ml_status top_dataset_sample_batch_from_partition(const top_dataset* ds,
                                                  ml_rng* rng,
                                                  top_dataset_partition partition,
                                                  top_batch_u8* out_batch) {
    size_t base;
    size_t span;
    size_t valid_start_count;
    size_t x_count;
    int row;

    if (ds == NULL || rng == NULL || out_batch == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (partition != TOP_DATASET_PARTITION_TRAIN &&
        partition != TOP_DATASET_PARTITION_VALIDATION &&
        partition != TOP_DATASET_PARTITION_TEST) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!top_dataset_is_valid(ds) || ds->tokens == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (out_batch->x == NULL || out_batch->y == NULL || out_batch->B <= 0 || out_batch->ctx <= 0) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if ((size_t)out_batch->B > ((size_t)-1) / (size_t)out_batch->ctx) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    x_count = (size_t)out_batch->B * (size_t)out_batch->ctx;
    if (!top_dataset_sampling_storage_is_disjoint(ds, rng, out_batch, x_count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (partition == TOP_DATASET_PARTITION_TRAIN) {
        base = 0;
        span = ds->train_n > 0 ? ds->train_n : ds->n;
    } else if (partition == TOP_DATASET_PARTITION_VALIDATION) {
        if (ds->train_n == 0 || ds->val_n == 0) {
            return ML_STATUS_INVALID_ARGUMENT;
        }

        base = ds->train_n;
        span = ds->val_n;
    } else {
        if (ds->test_n == 0u) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        base = ds->train_n + ds->val_n;
        span = ds->test_n;
    }

    if (span <= (size_t)out_batch->ctx) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    valid_start_count = span - (size_t)out_batch->ctx;

    for (row = 0; row < out_batch->B; ++row) {
        size_t offset;
        size_t start;
        int j;

        if (top_dataset_uniform_offset(rng, valid_start_count, &offset) != ML_STATUS_OK) {
            return ML_STATUS_INVALID_STATE;
        }
        start = base + offset;

        for (j = 0; j < out_batch->ctx; ++j) {
            out_batch->x[(size_t)row * (size_t)out_batch->ctx + (size_t)j] =
                ds->tokens[start + (size_t)j];
        }

        out_batch->y[row] = ds->tokens[start + (size_t)out_batch->ctx];
    }

    return ML_STATUS_OK;
}

ml_status top_dataset_sample_batch(const top_dataset* ds,
                                   ml_rng* rng,
                                   int is_train,
                                   top_batch_u8* out_batch) {
    if (is_train != 0 && is_train != 1) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    return top_dataset_sample_batch_from_partition(
        ds, rng,
        is_train ? TOP_DATASET_PARTITION_TRAIN :
                   TOP_DATASET_PARTITION_VALIDATION,
        out_batch);
}
