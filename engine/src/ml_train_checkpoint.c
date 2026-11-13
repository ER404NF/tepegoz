#include "ml_train.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Platform-native representation, like the surrounding model format.
 * No pointers are persisted. Zero initialization makes padding deterministic. */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t completed_steps;
    uint64_t adam_step;
    uint64_t dataset_n;
    uint64_t train_n;
    uint64_t seed;
    uint32_t dataset_crc;
    uint32_t train_state;
    uint32_t train_initial;
    uint32_t eval_state;
    uint32_t eval_initial;
    int32_t optimizer;
    int32_t batch;
    int32_t eval_every;
    int32_t save_every;
    double lr;
    double beta1;
    double beta2;
    double eps;
} train_checkpoint_header;

#define TRAIN_STATE_MAGIC 0x54524E32u

static size_t adam_buffers(const ml_train_context* tc, f32** arrays, size_t* counts) {
    const ml_adam_state* a = &tc->adam;
    size_t total = 0;
    size_t i;
    arrays[0] = a->m_embedding.data; arrays[1] = a->v_embedding.data;
    arrays[2] = a->m_w1.data; arrays[3] = a->v_w1.data;
    arrays[4] = a->m_b1; arrays[5] = a->v_b1;
    arrays[6] = a->m_w2.data; arrays[7] = a->v_w2.data;
    arrays[8] = a->m_b2; arrays[9] = a->v_b2;
    counts[0] = counts[1] = (size_t)256 * tc->model.d_embed;
    counts[2] = counts[3] = (size_t)tc->model.ctx * tc->model.d_embed * tc->model.h_dim;
    counts[4] = counts[5] = (size_t)tc->model.h_dim;
    counts[6] = counts[7] = (size_t)256 * tc->model.h_dim;
    counts[8] = counts[9] = 256;
    for (i = 0; i < 10; ++i) {
        if (counts[i] > (size_t)ML_CKPT_MAX_BYTES / sizeof(f32) ||
            total > (size_t)ML_CKPT_MAX_BYTES - counts[i] * sizeof(f32)) return 0;
        total += counts[i] * sizeof(f32);
    }
    return total;
}

static void capture_header(train_checkpoint_header* h, const ml_train_context* tc, const ml_cli_config* cfg) {
    memset(h, 0, sizeof(*h));
    h->magic = TRAIN_STATE_MAGIC;
    h->version = 1;
    h->completed_steps = tc->completed_steps;
    h->adam_step = cfg->optimizer == ML_CLI_OPTIMIZER_ADAM ? (uint64_t)tc->adam.step : 0;
    h->dataset_n = tc->dataset.n;
    h->train_n = tc->dataset.train_n;
    h->dataset_crc = ml_checkpoint_crc32(UINT32_MAX, tc->dataset.tokens, tc->dataset.n) ^ UINT32_MAX;
    h->seed = cfg->seed;
    h->train_state = tc->train_rng.state;
    h->train_initial = tc->train_rng.initial_seed;
    h->eval_state = tc->eval_rng.state;
    h->eval_initial = tc->eval_rng.initial_seed;
    h->optimizer = cfg->optimizer;
    h->batch = cfg->batch;
    h->eval_every = cfg->eval_every;
    h->save_every = cfg->save_every;
    h->lr = cfg->lr;
    if (cfg->optimizer == ML_CLI_OPTIMIZER_ADAM) {
        h->beta1 = cfg->beta1; h->beta2 = cfg->beta2; h->eps = cfg->eps;
    }
}

ml_status ml_train_save_checkpoint(const ml_train_context* tc, const ml_cli_config* cfg, const char* path) {
    train_checkpoint_header h;
    f32* arrays[10];
    size_t counts[10];
    size_t bytes = 0;
    size_t offset;
    size_t i;
    unsigned char* payload;
    ml_status status;
    if (tc == NULL || cfg == NULL || path == NULL || !ml_model_is_valid(&tc->model) ||
        !top_dataset_is_valid(&tc->dataset) || tc->dataset.tokens == NULL ||
        tc->train_rng.is_seeded != 1 || tc->eval_rng.is_seeded != 1 ||
        !tc->train_rng.state || !tc->train_rng.initial_seed || !tc->eval_rng.state || !tc->eval_rng.initial_seed ||
        ml_cli_validate_training_numeric(cfg) != ML_STATUS_OK) return ML_STATUS_INVALID_ARGUMENT;
    if (cfg->optimizer == ML_CLI_OPTIMIZER_ADAM) {
        if (!ml_adam_state_is_valid(&tc->adam, &tc->model) || tc->adam.step < 0) return ML_STATUS_INVALID_STATE;
        bytes = adam_buffers(tc, arrays, counts);
        if (bytes == 0) return ML_STATUS_INVALID_STATE;
        for (i = 0; i < 10; ++i) {
            size_t j;
            for (j = 0; j < counts[i]; ++j)
                if (!isfinite(arrays[i][j]) || (i % 2 == 1 && arrays[i][j] < 0)) return ML_STATUS_INVALID_STATE;
        }
    }
    if (bytes > (size_t)ML_CKPT_MAX_BYTES - sizeof(h)) return ML_STATUS_INVALID_ARGUMENT;
    capture_header(&h, tc, cfg);
    payload = (unsigned char*)malloc(sizeof(h) + bytes);
    if (payload == NULL) return ML_STATUS_ERROR;
    memcpy(payload, &h, sizeof(h));
    offset = sizeof(h);
    if (bytes != 0) for (i = 0; i < 10; ++i) {
        memcpy(payload + offset, arrays[i], counts[i] * sizeof(f32));
        offset += counts[i] * sizeof(f32);
    }
    status = ml_model_save_checkpoint_extended(&tc->model, path, payload, offset);
    free(payload);
    return status;
}

ml_status ml_train_restore_checkpoint(ml_train_context* tc, const ml_cli_config* cfg,
                                      const void* extension, size_t extension_bytes) {
    train_checkpoint_header h;
    train_checkpoint_header expected;
    f32* arrays[10];
    size_t counts[10];
    size_t bytes = 0;
    size_t offset = sizeof(h);
    size_t i;
    if (tc == NULL || cfg == NULL || extension == NULL || extension_bytes < sizeof(h) ||
        !ml_model_is_valid(&tc->model) || !top_dataset_is_valid(&tc->dataset) ||
        tc->dataset.tokens == NULL) return ML_STATUS_INVALID_ARGUMENT;
    memcpy(&h, extension, sizeof(h));
    capture_header(&expected, tc, cfg);
    if (h.magic != TRAIN_STATE_MAGIC || h.version != 1 ||
        h.dataset_n != expected.dataset_n || h.train_n != expected.train_n || h.dataset_crc != expected.dataset_crc ||
        h.seed != expected.seed || h.optimizer != expected.optimizer || h.batch != expected.batch ||
        h.eval_every != expected.eval_every || h.save_every != expected.save_every ||
        h.lr != expected.lr || h.beta1 != expected.beta1 || h.beta2 != expected.beta2 || h.eps != expected.eps ||
        !h.train_state || !h.train_initial || !h.eval_state || !h.eval_initial ||
        h.adam_step > LONG_MAX || (h.optimizer == ML_CLI_OPTIMIZER_SGD && h.adam_step != 0)) return ML_STATUS_INVALID_ARGUMENT;
    if (cfg->optimizer == ML_CLI_OPTIMIZER_ADAM) {
        if (!ml_adam_state_is_valid(&tc->adam, &tc->model)) return ML_STATUS_INVALID_STATE;
        bytes = adam_buffers(tc, arrays, counts);
        if (bytes == 0) return ML_STATUS_INVALID_ARGUMENT;
    }
    if (extension_bytes != sizeof(h) + bytes) return ML_STATUS_INVALID_ARGUMENT;
    if (bytes != 0) for (i = 0; i < 10; ++i) {
        size_t j;
        memcpy(arrays[i], (const unsigned char*)extension + offset, counts[i] * sizeof(f32));
        offset += counts[i] * sizeof(f32);
        for (j = 0; j < counts[i]; ++j)
            if (!isfinite(arrays[i][j]) || (i % 2 == 1 && arrays[i][j] < 0)) return ML_STATUS_INVALID_ARGUMENT;
    }
    tc->completed_steps = h.completed_steps;
    tc->adam.step = (long)h.adam_step;
    tc->train_rng.state = h.train_state; tc->train_rng.initial_seed = h.train_initial; tc->train_rng.is_seeded = 1;
    tc->eval_rng.state = h.eval_state; tc->eval_rng.initial_seed = h.eval_initial; tc->eval_rng.is_seeded = 1;
    return ML_STATUS_OK;
}
