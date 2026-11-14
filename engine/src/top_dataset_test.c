#include "top_dataset_test.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "ml_console.h"
#include "ml_rng.h"
#include "top_dataset.h"

static int dataset_is_empty_for_test(const top_dataset* ds) {
    return ds != NULL && ds->tokens == NULL && ds->n == 0u &&
           ds->train_n == 0u && ds->val_n == 0u && ds->test_n == 0u &&
           ds->tokenizer.version == 0u && ds->tokenizer.kind == 0u &&
           ds->tokenizer.vocab_size == 0u && ds->tokenizer.bos_token == 0u &&
           ds->tokenizer.eos_token == 0u && ds->tokenizer.pad_token == 0u &&
           ds->tokenizer.unk_token == 0u;
}

static int batch_is_empty_for_test(const top_batch_u8* batch) {
    return batch != NULL && batch->x == NULL && batch->y == NULL &&
           batch->B == 0 && batch->ctx == 0;
}

static ml_status top_dataset_test_write_file(const char* path,
                                             const unsigned char* data,
                                             size_t n) {
    FILE* file;

    if (path == NULL || (data == NULL && n > 0)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    file = fopen(path, "wb");
    if (file == NULL) {
        return ML_STATUS_IO_ERROR;
    }

    if (n > 0 && fwrite(data, 1u, n, file) != n) {
        fclose(file);
        return ML_STATUS_IO_ERROR;
    }

    fclose(file);
    return ML_STATUS_OK;
}

static ml_status top_dataset_test_load_bytes(void) {
    const char* path = "top_dataset_test_tiny.txt";
    const unsigned char data[] = {'h', 'e', 'l', 'l', 'o'};
    top_dataset ds;

    top_dataset_set_empty(&ds);

    if (top_dataset_test_write_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_load_bytes(&ds, path) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ds.n != 5u || !top_dataset_is_valid(&ds) ||
        !ml_tokenizer_is_valid(&ds.tokenizer) ||
        ds.tokens[0] != 'h' ||
        ds.tokens[1] != 'e' ||
        ds.tokens[2] != 'l' ||
        ds.tokens[3] != 'l' ||
        ds.tokens[4] != 'o') {
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    top_dataset_free(&ds);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status top_dataset_test_load_rejects_path_alias(void) {
    union {
        top_dataset ds;
        char path[sizeof(top_dataset)];
    } alias;
    static const char path_text[] = "dataset-alias";

    if (sizeof(path_text) > sizeof(alias.path)) {
        return ML_STATUS_ERROR;
    }
    memcpy(alias.path, path_text, sizeof(path_text));

    if (top_dataset_load_bytes(&alias.ds, alias.path) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(alias.path, path_text, sizeof(path_text)) != 0) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_dataset_test_split(void) {
    const char* path = "top_dataset_test_split.txt";
    unsigned char data[100];
    top_dataset ds;
    size_t i;

    top_dataset_set_empty(&ds);

    for (i = 0; i < sizeof(data); ++i) {
        data[i] = (unsigned char)('a' + (i % 26u));
    }

    if (top_dataset_test_write_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_load_bytes(&ds, path) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_split(&ds, 0.9) != ML_STATUS_OK) {
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ds.train_n != 90u || ds.val_n != 10u || ds.test_n != 0u ||
        ds.train_n + ds.val_n != ds.n) {
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    top_dataset_free(&ds);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status top_dataset_test_split_three(void) {
    uint8_t tokens[11];
    uint8_t short_tokens[2] = {0u, 1u};
    top_dataset ds;
    top_dataset short_ds;
    size_t i;

    for (i = 0u; i < sizeof(tokens); ++i) {
        tokens[i] = (uint8_t)i;
    }
    top_dataset_identity_set_empty(&ds.identity);
    ds.tokens = tokens;
    ds.n = 10u;
    ds.train_n = 0u;
    ds.val_n = 0u;
    ds.test_n = 0u;
    if (ml_tokenizer_init_byte(&ds.tokenizer) != ML_STATUS_OK ||
        top_dataset_split_three(&ds, 6u, 2u, 2u) != ML_STATUS_OK ||
        ds.train_n != 6u || ds.val_n != 2u || ds.test_n != 2u ||
        !top_dataset_is_valid(&ds)) {
        return ML_STATUS_ERROR;
    }
    ds.n = sizeof(tokens);
    ds.train_n = 0u;
    ds.val_n = 0u;
    ds.test_n = 0u;
    if (top_dataset_split_three(&ds, 8u, 1u, 1u) != ML_STATUS_OK ||
        ds.train_n != 8u || ds.val_n != 1u || ds.test_n != 2u) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_split_three(&ds, 0u, 1u, 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        top_dataset_split_three(&ds, UINT32_MAX, 1u, 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ds.train_n != 8u || ds.val_n != 1u || ds.test_n != 2u) {
        return ML_STATUS_ERROR;
    }

    top_dataset_identity_set_empty(&short_ds.identity);
    short_ds.tokens = short_tokens;
    short_ds.n = sizeof(short_tokens);
    short_ds.train_n = 0u;
    short_ds.val_n = 0u;
    short_ds.test_n = 0u;
    if (ml_tokenizer_init_byte(&short_ds.tokenizer) != ML_STATUS_OK ||
        top_dataset_split_three(&short_ds, 1u, 1u, 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        short_ds.train_n != 0u || short_ds.val_n != 0u ||
        short_ds.test_n != 0u) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_dataset_test_batch_alloc_free(void) {
    top_batch_u8 batch;

    top_batch_set_empty(&batch);

    if (top_batch_alloc(&batch, 4, 3) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (batch.x == NULL || batch.y == NULL || batch.B != 4 || batch.ctx != 3) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }

    top_batch_free(&batch);

    if (batch.x != NULL || batch.y != NULL || batch.B != 0 || batch.ctx != 0) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_dataset_test_sample_alignment(void) {
    const char* path = "top_dataset_test_sample.txt";
    const unsigned char data[] = {'h', 'e', 'l', 'l', 'o'};
    top_dataset ds;
    top_batch_u8 batch;
    ml_rng rng;

    memset(&ds, 0xA5, sizeof(ds));
    memset(&batch, 0xA5, sizeof(batch));
    ml_rng_reset(&rng);

    if (top_dataset_test_write_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_load_bytes(&ds, path) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (top_batch_alloc(&batch, 1, 2) != ML_STATUS_OK) {
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_seed(&rng, 1u)) {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_sample_batch(&ds, &rng, 1, &batch) != ML_STATUS_OK) {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (batch.x[0] != 'h' || batch.x[1] != 'e' || batch.y[0] != 'l') {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    top_batch_free(&batch);
    top_dataset_free(&ds);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status top_dataset_test_deterministic_sampling(void) {
    const char* path = "top_dataset_test_deterministic.txt";
    const unsigned char data[] = {
        'h', 'e', 'l', 'l', 'o', ' ',
        'w', 'o', 'r', 'l', 'd'
    };

    top_dataset ds;
    top_batch_u8 a;
    top_batch_u8 b;
    ml_rng rng_a;
    ml_rng rng_b;
    size_t x_count;

    top_dataset_set_empty(&ds);
    top_batch_set_empty(&a);
    top_batch_set_empty(&b);
    ml_rng_reset(&rng_a);
    ml_rng_reset(&rng_b);

    if (top_dataset_test_write_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_load_bytes(&ds, path) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (top_batch_alloc(&a, 4, 3) != ML_STATUS_OK ||
        top_batch_alloc(&b, 4, 3) != ML_STATUS_OK) {
        top_batch_free(&a);
        top_batch_free(&b);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_seed(&rng_a, 123u) || !ml_rng_seed(&rng_b, 123u)) {
        top_batch_free(&a);
        top_batch_free(&b);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_sample_batch(&ds, &rng_a, 1, &a) != ML_STATUS_OK ||
        top_dataset_sample_batch(&ds, &rng_b, 1, &b) != ML_STATUS_OK) {
        top_batch_free(&a);
        top_batch_free(&b);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    x_count = (size_t)a.B * (size_t)a.ctx;

    if (memcmp(a.x, b.x, x_count) != 0 || memcmp(a.y, b.y, (size_t)a.B) != 0) {
        top_batch_free(&a);
        top_batch_free(&b);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    top_batch_free(&a);
    top_batch_free(&b);
    top_dataset_free(&ds);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status top_dataset_test_invalid_inputs(void) {
    const char* empty_path = "top_dataset_test_empty.txt";
    const char* short_path = "top_dataset_test_short.txt";
    const unsigned char short_data[] = {'h', 'i'};
    top_dataset ds;
    top_batch_u8 batch;
    ml_rng rng;

    top_dataset_set_empty(&ds);
    top_batch_set_empty(&batch);
    ml_rng_reset(&rng);

    if (top_dataset_load_bytes(NULL, short_path) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_load_bytes(&ds, NULL) != ML_STATUS_INVALID_ARGUMENT ||
        !dataset_is_empty_for_test(&ds)) {
        return ML_STATUS_ERROR;
    }

    if (top_batch_alloc(&batch, 0, 2) != ML_STATUS_INVALID_ARGUMENT ||
        !batch_is_empty_for_test(&batch)) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_write_file(empty_path, NULL, 0u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_load_bytes(&ds, empty_path) == ML_STATUS_OK) {
        top_dataset_free(&ds);
        remove(empty_path);
        return ML_STATUS_ERROR;
    }

    remove(empty_path);

    if (top_dataset_test_write_file(short_path, short_data, sizeof(short_data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_load_bytes(&ds, short_path) != ML_STATUS_OK) {
        remove(short_path);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_split(&ds, NAN) != ML_STATUS_INVALID_ARGUMENT ||
        top_dataset_split(&ds, INFINITY) != ML_STATUS_INVALID_ARGUMENT ||
        ds.train_n != 0u || ds.val_n != 0u || ds.test_n != 0u) {
        top_dataset_free(&ds);
        remove(short_path);
        return ML_STATUS_ERROR;
    }

    if (top_batch_alloc(&batch, 1, 2) != ML_STATUS_OK) {
        top_dataset_free(&ds);
        remove(short_path);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_seed(&rng, 1u)) {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(short_path);
        return ML_STATUS_ERROR;
    }

    /* Corrupt split metadata must be rejected before deriving an index. */
    ds.train_n = 100u;
    ds.val_n = 100u;
    ds.test_n = 0u;
    if (top_dataset_sample_batch(&ds, &rng, 1, &batch) != ML_STATUS_INVALID_ARGUMENT) {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(short_path);
        return ML_STATUS_ERROR;
    }
    ds.train_n = 0u;
    ds.val_n = 0u;
    ds.test_n = 0u;

    if (top_dataset_sample_batch(&ds, &rng, 1, &batch) == ML_STATUS_OK) {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(short_path);
        return ML_STATUS_ERROR;
    }

    top_batch_free(&batch);
    top_dataset_free(&ds);
    remove(short_path);
    return ML_STATUS_OK;
}

static ml_status top_dataset_test_three_way_sampling(void) {
    uint8_t tokens[32];
    top_dataset ds;
    top_batch_u8 batch;
    ml_rng rng;
    uint32_t state_before;
    int row;

    for (row = 0; row < (int)sizeof(tokens); ++row) {
        tokens[row] = (uint8_t)row;
    }
    top_dataset_identity_set_empty(&ds.identity);
    ds.tokens = tokens;
    ds.n = sizeof(tokens);
    ds.train_n = 0u;
    ds.val_n = 0u;
    ds.test_n = 0u;
    top_batch_set_empty(&batch);
    ml_rng_reset(&rng);
    if (ml_tokenizer_init_byte(&ds.tokenizer) != ML_STATUS_OK ||
        top_dataset_split_three(&ds, 2u, 1u, 1u) != ML_STATUS_OK ||
        ds.train_n != 16u || ds.val_n != 8u || ds.test_n != 8u ||
        top_batch_alloc(&batch, 16, 2) != ML_STATUS_OK ||
        !ml_rng_seed(&rng, 17u)) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_sample_batch_from_partition(
            &ds, &rng, TOP_DATASET_PARTITION_TRAIN, &batch) != ML_STATUS_OK) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }
    for (row = 0; row < batch.B; ++row) {
        if (batch.x[(size_t)row * 2u] >= 14u ||
            batch.x[(size_t)row * 2u + 1u] !=
                (uint8_t)(batch.x[(size_t)row * 2u] + 1u) ||
            batch.y[row] != (uint8_t)(batch.x[(size_t)row * 2u] + 2u)) {
            top_batch_free(&batch);
            return ML_STATUS_ERROR;
        }
    }

    if (top_dataset_sample_batch_from_partition(
            &ds, &rng, TOP_DATASET_PARTITION_VALIDATION, &batch) != ML_STATUS_OK) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }
    for (row = 0; row < batch.B; ++row) {
        if (batch.x[(size_t)row * 2u] < 16u ||
            batch.x[(size_t)row * 2u] >= 22u ||
            batch.x[(size_t)row * 2u + 1u] !=
                (uint8_t)(batch.x[(size_t)row * 2u] + 1u) ||
            batch.y[row] != (uint8_t)(batch.x[(size_t)row * 2u] + 2u) ||
            batch.y[row] >= 24u) {
            top_batch_free(&batch);
            return ML_STATUS_ERROR;
        }
    }

    if (top_dataset_sample_batch_from_partition(
            &ds, &rng, TOP_DATASET_PARTITION_TEST, &batch) != ML_STATUS_OK) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }
    for (row = 0; row < batch.B; ++row) {
        if (batch.x[(size_t)row * 2u] < 24u ||
            batch.x[(size_t)row * 2u] >= 30u ||
            batch.x[(size_t)row * 2u + 1u] !=
                (uint8_t)(batch.x[(size_t)row * 2u] + 1u) ||
            batch.y[row] != (uint8_t)(batch.x[(size_t)row * 2u] + 2u) ||
            batch.y[row] > 31u) {
            top_batch_free(&batch);
            return ML_STATUS_ERROR;
        }
    }

    state_before = rng.state;
    memset(batch.x, 0xa5, (size_t)batch.B * (size_t)batch.ctx);
    memset(batch.y, 0xa5, (size_t)batch.B);
    ds.test_n = 7u;
    if (top_dataset_sample_batch_from_partition(
            &ds, &rng, TOP_DATASET_PARTITION_TEST, &batch) !=
            ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || batch.x[0] != 0xa5u || batch.y[0] != 0xa5u) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }
    ds.test_n = 8u;
    if (top_dataset_sample_batch_from_partition(
            &ds, &rng, (top_dataset_partition)3, &batch) !=
            ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || batch.x[0] != 0xa5u || batch.y[0] != 0xa5u) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_split(&ds, 0.75) != ML_STATUS_OK || ds.test_n != 0u ||
        top_dataset_sample_batch_from_partition(
            &ds, &rng, TOP_DATASET_PARTITION_TEST, &batch) !=
            ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || batch.x[0] != 0xa5u || batch.y[0] != 0xa5u) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }

    top_batch_free(&batch);
    return ML_STATUS_OK;
}

static ml_status top_dataset_test_validation_sampling(void) {
    const char* path = "top_dataset_test_val_sampling.txt";
    const unsigned char data[] = {
        'a', 'b', 'c', 'd', 'e',
        'f', 'g', 'h', 'i', 'j'
    };

    top_dataset ds;
    top_batch_u8 batch;
    ml_rng rng;

    top_dataset_set_empty(&ds);
    top_batch_set_empty(&batch);
    ml_rng_reset(&rng);

    if (top_dataset_test_write_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (top_dataset_load_bytes(&ds, path) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    /*
     * train_n = 6, val_n = 4
     *
     * Train range: a b c d e f
     * Val range:   g h i j
     *
     * With ctx = 2, valid validation starts are:
     * start = 6 -> x = g h, y = i
     * start = 7 -> x = h i, y = j
     */
    if (top_dataset_split(&ds, 0.6) != ML_STATUS_OK) {
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (top_batch_alloc(&batch, 1, 2) != ML_STATUS_OK) {
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (!ml_rng_seed(&rng, 1u)) {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_sample_batch(&ds, &rng, 0, &batch) != ML_STATUS_OK) {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /*
     * The exact sampled validation start depends on RNG,
     * but it must stay inside the validation range only.
     */
    if (!((batch.x[0] == 'g' && batch.x[1] == 'h' && batch.y[0] == 'i') ||
          (batch.x[0] == 'h' && batch.x[1] == 'i' && batch.y[0] == 'j'))) {
        top_batch_free(&batch);
        top_dataset_free(&ds);
        remove(path);
        return ML_STATUS_ERROR;
    }

    top_batch_free(&batch);
    top_dataset_free(&ds);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status top_dataset_test_sampling_rejects_modulo_remainder(void) {
    uint8_t tokens[11];
    uint8_t x[1];
    uint8_t y[1];
    top_dataset ds;
    top_batch_u8 batch;
    ml_rng rng;
    int i;

    for (i = 0; i < 11; ++i) {
        tokens[i] = (uint8_t)i;
    }

    top_dataset_identity_set_empty(&ds.identity);
    ds.tokens = tokens;
    ds.n = 11u;
    ds.train_n = 0u;
    ds.val_n = 0u;
    ds.test_n = 0u;
    if (ml_tokenizer_init_byte(&ds.tokenizer) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    batch.x = x;
    batch.y = y;
    batch.B = 1;
    batch.ctx = 1;
    x[0] = 255u;
    y[0] = 255u;

    /* For bound 10 the unbiased threshold is 6. This seed produces raw=1
     * first (must be rejected), then raw=270369, selecting offset 9. */
    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, 4071982377u) ||
        top_dataset_sample_batch(&ds, &rng, 1, &batch) != ML_STATUS_OK ||
        x[0] != 9u || y[0] != 10u) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status top_dataset_test_sampling_rejects_overlapping_storage(void) {
    uint8_t tokens[4] = {0u, 1u, 2u, 3u};
    uint8_t output_storage[3] = {9u, 9u, 9u};
    uint8_t separate_y[1] = {9u};
    top_dataset ds;
    top_dataset alias_ds;
    top_batch_u8 batch;
    ml_rng rng;
    union {
        ml_rng rng;
        uint8_t bytes[sizeof(ml_rng)];
    } rng_buffer_alias;
    uint32_t state_before;

    top_dataset_identity_set_empty(&ds.identity);
    ds.tokens = tokens;
    ds.n = 4u;
    ds.train_n = 0u;
    ds.val_n = 0u;
    ds.test_n = 0u;
    if (ml_tokenizer_init_byte(&ds.tokenizer) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    batch.B = 1;
    batch.ctx = 2;
    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, 1u)) {
        return ML_STATUS_ERROR;
    }
    state_before = rng.state;

    ds.tokenizer.kind = ML_TOKENIZER_KIND_EMPTY;
    batch.x = &output_storage[0];
    batch.y = separate_y;
    if (top_dataset_sample_batch(&ds, &rng, 1, &batch) !=
            ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || output_storage[0] != 9u ||
        separate_y[0] != 9u ||
        ml_tokenizer_init_byte(&ds.tokenizer) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    batch.x = &tokens[1];
    batch.y = separate_y;
    if (top_dataset_sample_batch(&ds, &rng, 1, &batch) != ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || tokens[1] != 1u || separate_y[0] != 9u) {
        return ML_STATUS_ERROR;
    }

    batch.x = &output_storage[0];
    batch.y = &tokens[1];
    if (top_dataset_sample_batch(&ds, &rng, 1, &batch) != ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || output_storage[0] != 9u || tokens[1] != 1u) {
        return ML_STATUS_ERROR;
    }

    batch.x = &output_storage[0];
    batch.y = &output_storage[1];
    if (top_dataset_sample_batch(&ds, &rng, 1, &batch) != ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || output_storage[0] != 9u || output_storage[1] != 9u) {
        return ML_STATUS_ERROR;
    }

    batch.x = &output_storage[0];
    batch.y = &output_storage[2];
    if (top_dataset_sample_batch(&ds, &rng, 2, &batch) != ML_STATUS_INVALID_ARGUMENT ||
        top_dataset_sample_batch(&ds, &rng, -1, &batch) != ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || output_storage[0] != 9u || output_storage[2] != 9u) {
        return ML_STATUS_ERROR;
    }

    top_dataset_identity_set_empty(&alias_ds.identity);
    alias_ds.tokens = rng_buffer_alias.bytes;
    alias_ds.n = sizeof(rng_buffer_alias.bytes);
    alias_ds.train_n = 0u;
    alias_ds.val_n = 0u;
    alias_ds.test_n = 0u;
    if (ml_tokenizer_init_byte(&alias_ds.tokenizer) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    batch.x = &output_storage[0];
    batch.y = separate_y;
    batch.B = 1;
    batch.ctx = 2;
    ml_rng_reset(&rng_buffer_alias.rng);
    if (!ml_rng_seed(&rng_buffer_alias.rng, 5u)) {
        return ML_STATUS_ERROR;
    }
    state_before = rng_buffer_alias.rng.state;
    if (top_dataset_sample_batch(&alias_ds, &rng_buffer_alias.rng, 1, &batch) !=
            ML_STATUS_INVALID_ARGUMENT ||
        rng_buffer_alias.rng.state != state_before || output_storage[0] != 9u) {
        return ML_STATUS_ERROR;
    }

    alias_ds = ds;
    batch.x = rng_buffer_alias.bytes;
    if (top_dataset_sample_batch(&alias_ds, &rng_buffer_alias.rng, 1, &batch) !=
            ML_STATUS_INVALID_ARGUMENT ||
        rng_buffer_alias.rng.state != state_before || separate_y[0] != 9u) {
        return ML_STATUS_ERROR;
    }

    alias_ds.tokens = (uint8_t*)&alias_ds;
    alias_ds.n = sizeof(alias_ds);
    alias_ds.train_n = 0u;
    alias_ds.val_n = 0u;
    alias_ds.test_n = 0u;
    if (ml_tokenizer_init_byte(&alias_ds.tokenizer) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    batch.x = &output_storage[0];
    state_before = rng.state;
    if (top_dataset_sample_batch(&alias_ds, &rng, 1, &batch) !=
            ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || output_storage[0] != 9u) {
        return ML_STATUS_ERROR;
    }

    alias_ds = ds;
    batch.x = (uint8_t*)&batch;
    if (top_dataset_sample_batch(&alias_ds, &rng, 1, &batch) !=
            ML_STATUS_INVALID_ARGUMENT ||
        rng.state != state_before || batch.B != 1 || batch.ctx != 2) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

ml_status top_run_dataset_tests(void) {
    ml_print_separator();
    printf("Running top_dataset tests...\n");
    ml_print_separator();

    if (top_dataset_test_load_bytes() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset load-bytes", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_load_rejects_path_alias() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset load-rejects-path-alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_split() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset split", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_split_three() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset split-three", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_batch_alloc_free() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset batch-alloc-free", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_sample_alignment() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset sample-alignment", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_deterministic_sampling() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset deterministic-sampling", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_sampling_rejects_modulo_remainder() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset unbiased-sampling", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_sampling_rejects_overlapping_storage() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset sampling-rejects-overlap", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_validation_sampling() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset validation-sampling", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_three_way_sampling() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset three-way-sampling", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (top_dataset_test_invalid_inputs() != ML_STATUS_OK) {
        ml_print_test_summary("top_dataset invalid-inputs", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("top_dataset tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
