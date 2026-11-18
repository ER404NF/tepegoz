#include "ml_transformer_infer.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ml_rng.h"
#include "ml_transformer.h"
#include "ml_transformer_checkpoint.h"

static ml_status transformer_select_token(mat_t logits,
                                          double temperature,
                                          int topk,
                                          ml_rng* rng,
                                          int* out_token) {
    int c;
    int best = 0;
    f32 best_value;
    double maximum;

    if (logits.rows != 1 || logits.cols != ML_TRANSFORMER_VOCAB_SIZE ||
        !isfinite(temperature) || !(temperature > 0.0) || topk < 0 ||
        topk > ML_TRANSFORMER_VOCAB_SIZE || rng == NULL || out_token == NULL ||
        !all_finite_f32(logits.data, ML_TRANSFORMER_VOCAB_SIZE)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    best_value = logits.data[0];
    for (c = 1; c < logits.cols; ++c) {
        if (logits.data[c] > best_value) {
            best_value = logits.data[c];
            best = c;
        }
    }
    if (topk == 1) {
        *out_token = best;
        return ML_STATUS_OK;
    }
    if (mat_topk_mask_inplace(logits, topk) != ML_STATUS_OK) return ML_STATUS_ERROR;
    maximum = (double)best_value;
    for (c = 0; c < logits.cols; ++c) {
        if (logits.data[c] == -INFINITY) continue;
        {
            const double scaled = ((double)logits.data[c] - maximum) / temperature;
            logits.data[c] = scaled < -(double)FLT_MAX ? -INFINITY : (f32)scaled;
        }
    }
    if (mat_softmax_rowwise_inplace(logits) != ML_STATUS_OK ||
        mat_sample_row_multinomial(logits, 0, rng, out_token) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

ml_status ml_transformer_roll_context(uint8_t* context,
                                      size_t* context_length,
                                      size_t capacity,
                                      uint8_t token) {
    if (context == NULL || context_length == NULL || capacity == 0u ||
        *context_length > capacity) return ML_STATUS_INVALID_ARGUMENT;
    if (*context_length < capacity) {
        context[(*context_length)++] = token;
    } else {
        memmove(context, context + 1u, capacity - 1u);
        context[capacity - 1u] = token;
    }
    return ML_STATUS_OK;
}

static int transformer_ranges_overlap(const void* first,
                                      size_t first_size,
                                      const void* second,
                                      size_t second_size) {
    const uintptr_t a = (uintptr_t)first;
    const uintptr_t b = (uintptr_t)second;
    if (first == NULL || second == NULL || first_size == 0u || second_size == 0u) {
        return 0;
    }
    if (a > UINTPTR_MAX - first_size || b > UINTPTR_MAX - second_size) return 1;
    return a < b + second_size && b < a + first_size;
}

static int transformer_checked_add(size_t a, size_t b, size_t* out) {
    if (out == NULL || a > SIZE_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static int transformer_checked_mul(size_t a, size_t b, size_t* out) {
    if (out == NULL || (a != 0u && b > SIZE_MAX / a)) return 0;
    *out = a * b;
    return 1;
}

static int transformer_kv_cache_storage_count(const ml_transformer_config* config,
                                              size_t* out_count) {
    size_t layer_width;
    size_t kv_width;
    size_t count;
    size_t value;
    int head_dim;

    if (config == NULL || out_count == NULL ||
        ml_transformer_config_head_dim(config, &head_dim) != ML_STATUS_OK ||
        !transformer_checked_mul((size_t)config->n_layers,
                                 (size_t)config->d_model, &layer_width) ||
        !transformer_checked_mul(layer_width, (size_t)config->max_seq_len,
                                 &kv_width) ||
        !transformer_checked_mul(kv_width, 2u, &count) ||
        !transformer_checked_mul(layer_width, 2u, &value) ||
        !transformer_checked_add(count, value, &count) ||
        !transformer_checked_mul((size_t)config->d_model, 5u, &value) ||
        !transformer_checked_add(count, value, &count) ||
        !transformer_checked_add(count, (size_t)config->d_ff, &count) ||
        !transformer_checked_add(count, (size_t)config->max_seq_len, &count) ||
        !transformer_checked_add(count, ML_TRANSFORMER_VOCAB_SIZE, &count) ||
        count > SIZE_MAX / sizeof(f32)) {
        return 0;
    }
    *out_count = count;
    return 1;
}

ml_status ml_transformer_kv_cache_element_count(
    const ml_transformer_config* config,
    size_t* output_count) {
    size_t count;
    if (output_count == NULL ||
        !transformer_kv_cache_storage_count(config, &count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    *output_count = count;
    return ML_STATUS_OK;
}

ml_status ml_transformer_kv_cache_byte_size(
    const ml_transformer_config* config,
    size_t* output_bytes) {
    size_t count;
    size_t bytes;
    if (output_bytes == NULL ||
        ml_transformer_kv_cache_element_count(config, &count) != ML_STATUS_OK ||
        !transformer_checked_mul(count, sizeof(f32), &bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    *output_bytes = bytes;
    return ML_STATUS_OK;
}

void ml_transformer_kv_cache_set_empty(ml_transformer_kv_cache* cache) {
    if (cache != NULL) memset(cache, 0, sizeof(*cache));
}

int ml_transformer_kv_cache_is_valid(const ml_transformer_kv_cache* cache,
                                     const ml_transformer* model) {
    size_t expected;
    return cache != NULL && ml_transformer_is_valid(model) &&
           cache->model == model &&
           memcmp(&cache->config, &model->config, sizeof(cache->config)) == 0 &&
           cache->length <= (size_t)cache->config.max_seq_len &&
           transformer_kv_cache_storage_count(&cache->config, &expected) &&
           cache->storage_count == expected && cache->storage != NULL &&
           ((cache->allocator.calloc_fn == NULL &&
             cache->allocator.free_fn == NULL) ||
            (cache->allocator.calloc_fn != NULL &&
             cache->allocator.free_fn != NULL));
}

ml_status ml_transformer_kv_cache_init(ml_transformer_kv_cache* cache,
                                       const ml_transformer* model) {
    return ml_transformer_kv_cache_init_with_allocator(cache, model, NULL);
}

ml_status ml_transformer_kv_cache_init_with_allocator(
    ml_transformer_kv_cache* cache,
    const ml_transformer* model,
    const ml_transformer_allocator* allocator) {
    ml_transformer_kv_cache empty;
    ml_transformer_kv_cache initialized;
    size_t count;

    if (cache == NULL || !ml_transformer_is_valid(model) ||
        !transformer_kv_cache_storage_count(&model->config, &count) ||
        (allocator != NULL &&
         ((allocator->calloc_fn == NULL) != (allocator->free_fn == NULL)))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    memset(&empty, 0, sizeof(empty));
    if (memcmp(cache, &empty, sizeof(empty)) != 0) return ML_STATUS_INVALID_ARGUMENT;
    memset(&initialized, 0, sizeof(initialized));
    if (allocator != NULL) initialized.allocator = *allocator;
    initialized.storage = initialized.allocator.calloc_fn != NULL
        ? (f32*)initialized.allocator.calloc_fn(initialized.allocator.ctx,
                                                count, sizeof(f32))
        : (f32*)calloc(count, sizeof(f32));
    if (initialized.storage == NULL) return ML_STATUS_ERROR;
    initialized.config = model->config;
    initialized.model = model;
    initialized.storage_count = count;
    *cache = initialized;
    return ML_STATUS_OK;
}

void ml_transformer_kv_cache_free(ml_transformer_kv_cache* cache) {
    if (cache == NULL) return;
    if (cache->storage != NULL && cache->allocator.free_fn != NULL) {
        cache->allocator.free_fn(cache->allocator.ctx, cache->storage);
    } else {
        free(cache->storage);
    }
    ml_transformer_kv_cache_set_empty(cache);
}

ml_status ml_transformer_kv_cache_reset(ml_transformer_kv_cache* cache,
                                        const ml_transformer* model) {
    if (!ml_transformer_kv_cache_is_valid(cache, model)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    memset(cache->storage, 0, cache->storage_count * sizeof(f32));
    cache->length = 0u;
    return ML_STATUS_OK;
}

static ml_status transformer_add_inplace(f32* destination,
                                         const f32* addition,
                                         int count) {
    int i;
    if (destination == NULL || addition == NULL || count <= 0 ||
        !all_finite_f32(destination, (size_t)count) ||
        !all_finite_f32(addition, (size_t)count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    for (i = 0; i < count; ++i) {
        const double value = (double)destination[i] + (double)addition[i];
        if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
            return ML_STATUS_INVALID_STATE;
        }
    }
    for (i = 0; i < count; ++i) destination[i] += addition[i];
    return ML_STATUS_OK;
}

static ml_status transformer_layernorm_one(f32* output,
                                           const f32* input,
                                           const f32* gamma,
                                           const f32* beta,
                                           int count) {
    double sum = 0.0;
    double mean;
    double variance = 0.0;
    double inv_std;
    int i;

    if (output == NULL || input == NULL || gamma == NULL || beta == NULL ||
        count <= 0 || !all_finite_f32(input, (size_t)count) ||
        !all_finite_f32(gamma, (size_t)count) ||
        !all_finite_f32(beta, (size_t)count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    for (i = 0; i < count; ++i) sum += (double)input[i];
    mean = sum / (double)count;
    for (i = 0; i < count; ++i) {
        const double centered = (double)input[i] - mean;
        variance += centered * centered;
    }
    variance /= (double)count;
    inv_std = 1.0 / sqrt(variance + (double)ML_TRANSFORMER_LAYERNORM_EPSILON);
    if (!isfinite(mean) || !isfinite(variance) || !isfinite(inv_std)) {
        return ML_STATUS_INVALID_STATE;
    }
    for (i = 0; i < count; ++i) {
        const double value = ((double)input[i] - mean) * inv_std *
                             (double)gamma[i] + (double)beta[i];
        if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
            return ML_STATUS_INVALID_STATE;
        }
        output[i] = (f32)value;
    }
    return ML_STATUS_OK;
}

static int transformer_output_overlaps_model(const void* output,
                                             size_t output_bytes,
                                             const ml_transformer* model) {
    int layer;

    if (transformer_ranges_overlap(output, output_bytes, model, sizeof(*model)) ||
        transformer_ranges_overlap(output, output_bytes, model->blocks,
                                   (size_t)model->config.n_layers *
                                       sizeof(*model->blocks)) ||
        transformer_ranges_overlap(output, output_bytes,
                                   model->token_embedding.data,
                                   (size_t)model->token_embedding.rows *
                                       (size_t)model->token_embedding.cols * sizeof(f32)) ||
        transformer_ranges_overlap(output, output_bytes,
                                   model->pos_embedding.data,
                                   (size_t)model->pos_embedding.rows *
                                       (size_t)model->pos_embedding.cols * sizeof(f32)) ||
        transformer_ranges_overlap(output, output_bytes, model->ln_f_gamma,
                                   (size_t)model->config.d_model * sizeof(f32)) ||
        transformer_ranges_overlap(output, output_bytes, model->ln_f_beta,
                                   (size_t)model->config.d_model * sizeof(f32)) ||
        transformer_ranges_overlap(output, output_bytes, model->w_out.data,
                                   (size_t)model->w_out.rows *
                                       (size_t)model->w_out.cols * sizeof(f32)) ||
        transformer_ranges_overlap(output, output_bytes, model->b_out,
                                   ML_TRANSFORMER_VOCAB_SIZE * sizeof(f32))) {
        return 1;
    }
    for (layer = 0; layer < model->config.n_layers; ++layer) {
        const ml_transformer_block* block = &model->blocks[layer];
        if (transformer_ranges_overlap(output, output_bytes, block->ln1_gamma,
                                       (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->ln1_beta,
                                       (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->w_q.data,
                                       (size_t)model->config.d_model *
                                           (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->w_k.data,
                                       (size_t)model->config.d_model *
                                           (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->w_v.data,
                                       (size_t)model->config.d_model *
                                           (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->w_o.data,
                                       (size_t)model->config.d_model *
                                           (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->ln2_gamma,
                                       (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->ln2_beta,
                                       (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->w_1.data,
                                       (size_t)model->config.d_model *
                                           (size_t)model->config.d_ff * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->b_1,
                                       (size_t)model->config.d_ff * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->w_2.data,
                                       (size_t)model->config.d_ff *
                                           (size_t)model->config.d_model * sizeof(f32)) ||
            transformer_ranges_overlap(output, output_bytes, block->b_2,
                                       (size_t)model->config.d_model * sizeof(f32))) {
            return 1;
        }
    }
    return 0;
}

ml_status ml_transformer_kv_cache_append(ml_transformer_kv_cache* cache,
                                         const ml_transformer* model,
                                         uint8_t token,
                                         mat_t logits) {
    const int d = model != NULL ? model->config.d_model : 0;
    const int f = model != NULL ? model->config.d_ff : 0;
    const int layers = model != NULL ? model->config.n_layers : 0;
    const int heads = model != NULL ? model->config.n_heads : 0;
    const int maximum = model != NULL ? model->config.max_seq_len : 0;
    int head_dim;
    size_t kv_width;
    size_t layer_width;
    f32* keys;
    f32* values;
    f32* new_keys;
    f32* new_values;
    f32* cursor;
    mat_t hidden;
    mat_t normalized;
    mat_t query;
    mat_t attention;
    mat_t temporary;
    mat_t ff1;
    mat_t scores;
    mat_t local_logits;
    size_t position;
    int layer;
    int channel;
    ml_status status = ML_STATUS_OK;

    if (!ml_transformer_kv_cache_is_valid(cache, model) ||
        ml_transformer_config_head_dim(&model->config, &head_dim) != ML_STATUS_OK ||
        cache->length >= (size_t)maximum || logits.data == NULL ||
        logits.rows != 1 || logits.cols != ML_TRANSFORMER_VOCAB_SIZE ||
        transformer_ranges_overlap(logits.data,
                                   ML_TRANSFORMER_VOCAB_SIZE * sizeof(f32),
                                   cache, sizeof(*cache)) ||
        transformer_ranges_overlap(logits.data,
                                   ML_TRANSFORMER_VOCAB_SIZE * sizeof(f32),
                                   cache->storage,
                                   cache->storage_count * sizeof(f32)) ||
        transformer_output_overlaps_model(
            logits.data, ML_TRANSFORMER_VOCAB_SIZE * sizeof(f32), model)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    position = cache->length;
    layer_width = (size_t)layers * (size_t)d;
    kv_width = layer_width * (size_t)maximum;
    keys = cache->storage;
    values = keys + kv_width;
    new_keys = values + kv_width;
    new_values = new_keys + layer_width;
    cursor = new_values + layer_width;
    hidden.data = cursor; hidden.rows = 1; hidden.cols = d; cursor += d;
    normalized.data = cursor; normalized.rows = 1; normalized.cols = d; cursor += d;
    query.data = cursor; query.rows = 1; query.cols = d; cursor += d;
    attention.data = cursor; attention.rows = 1; attention.cols = d; cursor += d;
    temporary.data = cursor; temporary.rows = 1; temporary.cols = d; cursor += d;
    ff1.data = cursor; ff1.rows = 1; ff1.cols = f; cursor += f;
    scores.data = cursor; scores.rows = 1; scores.cols = maximum; cursor += maximum;
    local_logits.data = cursor;
    local_logits.rows = 1;
    local_logits.cols = ML_TRANSFORMER_VOCAB_SIZE;

    for (channel = 0; channel < d; ++channel) {
        const double value =
            (double)model->token_embedding.data[(size_t)token * (size_t)d +
                                                (size_t)channel] +
            (double)model->pos_embedding.data[position * (size_t)d +
                                              (size_t)channel];
        if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
            status = ML_STATUS_INVALID_STATE;
            break;
        }
        hidden.data[channel] = (f32)value;
    }
    for (layer = 0; status == ML_STATUS_OK && layer < layers; ++layer) {
        const ml_transformer_block* block = &model->blocks[layer];
        f32* layer_key = new_keys + (size_t)layer * (size_t)d;
        f32* layer_value = new_values + (size_t)layer * (size_t)d;
        mat_t new_key = { layer_key, 1, d };
        mat_t new_value = { layer_value, 1, d };
        int head;

        status = transformer_layernorm_one(normalized.data, hidden.data,
                                           block->ln1_gamma, block->ln1_beta, d);
        if (status == ML_STATUS_OK) status = mat_matmul(query, normalized, block->w_q);
        if (status == ML_STATUS_OK) status = mat_matmul(new_key, normalized, block->w_k);
        if (status == ML_STATUS_OK) status = mat_matmul(new_value, normalized, block->w_v);
        for (head = 0; status == ML_STATUS_OK && head < heads; ++head) {
            const f32* q = query.data + (size_t)head * (size_t)head_dim;
            f32* head_output = attention.data + (size_t)head * (size_t)head_dim;
            double maximum_score = -INFINITY;
            double sum = 0.0;
            size_t key_position;

            for (key_position = 0u; key_position <= position; ++key_position) {
                const f32* key = key_position == position
                    ? layer_key + (size_t)head * (size_t)head_dim
                    : keys + (((size_t)layer * (size_t)heads + (size_t)head) *
                              (size_t)maximum + key_position) * (size_t)head_dim;
                double dot = 0.0;
                double score;
                for (channel = 0; channel < head_dim; ++channel) {
                    dot += (double)q[channel] * (double)key[channel];
                }
                score = dot / sqrt((double)head_dim);
                if (!isfinite(score) || fabs(score) > (double)FLT_MAX) {
                    status = ML_STATUS_INVALID_STATE;
                    break;
                }
                scores.data[key_position] = (f32)score;
                if (score > maximum_score) maximum_score = score;
            }
            for (key_position = 0u;
                 status == ML_STATUS_OK && key_position <= position;
                 ++key_position) {
                const double probability =
                    exp((double)scores.data[key_position] - maximum_score);
                if (!isfinite(probability) || probability > (double)FLT_MAX) {
                    status = ML_STATUS_INVALID_STATE;
                    break;
                }
                scores.data[key_position] = (f32)probability;
                sum += probability;
            }
            if (status == ML_STATUS_OK && (!(sum > 0.0) || !isfinite(sum))) {
                status = ML_STATUS_INVALID_STATE;
            }
            for (key_position = 0u;
                 status == ML_STATUS_OK && key_position <= position;
                 ++key_position) {
                scores.data[key_position] =
                    (f32)((double)scores.data[key_position] / sum);
            }
            for (channel = 0; status == ML_STATUS_OK && channel < head_dim;
                 ++channel) {
                double value = 0.0;
                for (key_position = 0u; key_position <= position; ++key_position) {
                    const f32* cached_value = key_position == position
                        ? layer_value + (size_t)head * (size_t)head_dim
                        : values + (((size_t)layer * (size_t)heads + (size_t)head) *
                                    (size_t)maximum + key_position) *
                                       (size_t)head_dim;
                    value += (double)scores.data[key_position] *
                             (double)cached_value[channel];
                }
                if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
                    status = ML_STATUS_INVALID_STATE;
                    break;
                }
                head_output[channel] = (f32)value;
            }
        }
        if (status == ML_STATUS_OK) status = mat_matmul(temporary, attention, block->w_o);
        if (status == ML_STATUS_OK) status = transformer_add_inplace(hidden.data,
                                                                     temporary.data, d);
        if (status == ML_STATUS_OK) {
            status = transformer_layernorm_one(normalized.data, hidden.data,
                                               block->ln2_gamma,
                                               block->ln2_beta, d);
        }
        if (status == ML_STATUS_OK) status = mat_matmul(ff1, normalized, block->w_1);
        if (status == ML_STATUS_OK) status = mat_add_bias_rowwise(ff1, block->b_1);
        if (status == ML_STATUS_OK) mat_relu_inplace(ff1);
        if (status == ML_STATUS_OK) status = mat_matmul(temporary, ff1, block->w_2);
        if (status == ML_STATUS_OK) status = mat_add_bias_rowwise(temporary, block->b_2);
        if (status == ML_STATUS_OK) status = transformer_add_inplace(hidden.data,
                                                                     temporary.data, d);
    }
    if (status == ML_STATUS_OK) {
        status = transformer_layernorm_one(normalized.data, hidden.data,
                                           model->ln_f_gamma, model->ln_f_beta, d);
    }
    if (status == ML_STATUS_OK) status = mat_matmul(local_logits, normalized, model->w_out);
    if (status == ML_STATUS_OK) status = mat_add_bias_rowwise(local_logits, model->b_out);
    if (status == ML_STATUS_OK &&
        !all_finite_f32(local_logits.data, ML_TRANSFORMER_VOCAB_SIZE)) {
        status = ML_STATUS_INVALID_STATE;
    }
    if (status != ML_STATUS_OK) return status;

    for (layer = 0; layer < layers; ++layer) {
        int head;
        for (head = 0; head < heads; ++head) {
            const size_t cache_offset =
                (((size_t)layer * (size_t)heads + (size_t)head) *
                 (size_t)maximum + position) * (size_t)head_dim;
            const size_t packed_offset = (size_t)layer * (size_t)d +
                                         (size_t)head * (size_t)head_dim;
            memcpy(keys + cache_offset, new_keys + packed_offset,
                   (size_t)head_dim * sizeof(f32));
            memcpy(values + cache_offset, new_values + packed_offset,
                   (size_t)head_dim * sizeof(f32));
        }
    }
    memcpy(logits.data, local_logits.data,
           ML_TRANSFORMER_VOCAB_SIZE * sizeof(f32));
    cache->length = position + 1u;
    return ML_STATUS_OK;
}

ml_status ml_transformer_generate_bytes_with_stats(
    const ml_cli_config* config,
    const uint8_t* prompt,
    size_t prompt_length,
    uint8_t* output,
    size_t output_capacity,
    size_t* out_count,
    ml_transformer_infer_stats* stats) {
    ml_transformer model;
    ml_transformer_kv_cache cache;
    ml_transformer_infer_stats local_stats = { 0u, 0u, 0u, 0u, 0u };
    ml_rng rng;
    uint8_t* context;
    uint8_t* generated;
    size_t context_length;
    size_t produced;
    f32 next_logits_values[ML_TRANSFORMER_VOCAB_SIZE];
    mat_t next_logits = {
        next_logits_values, 1, ML_TRANSFORMER_VOCAB_SIZE
    };
    ml_status status;

    if (config == NULL || config->arch != ML_CLI_ARCH_TRANSFORMER ||
        config->ckpt_path == NULL || prompt == NULL || prompt_length == 0u ||
        output == NULL || out_count == NULL || config->steps <= 0 ||
        output_capacity < (size_t)config->steps || !isfinite(config->temp) ||
        !(config->temp > 0.0) || config->topk < 0 ||
        config->topk > ML_TRANSFORMER_VOCAB_SIZE || config->seed == 0u ||
        config->seed > UINT32_MAX ||
        transformer_ranges_overlap(output, (size_t)config->steps,
                                   out_count, sizeof(*out_count)) ||
        (stats != NULL &&
         (transformer_ranges_overlap(output, (size_t)config->steps,
                                     stats, sizeof(*stats)) ||
          transformer_ranges_overlap(out_count, sizeof(*out_count),
                                     stats, sizeof(*stats))))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    ml_transformer_set_empty(&model);
    ml_transformer_kv_cache_set_empty(&cache);
    ml_rng_reset(&rng);
    status = ml_transformer_checkpoint_load_model(&model, config->ckpt_path);
    if (status != ML_STATUS_OK || !ml_rng_seed(&rng, (uint32_t)config->seed)) {
        ml_transformer_free(&model);
        return status == ML_STATUS_OK ? ML_STATUS_ERROR : status;
    }
    context = (uint8_t*)malloc((size_t)model.config.max_seq_len);
    generated = (uint8_t*)malloc((size_t)config->steps);
    if (context == NULL || generated == NULL) {
        free(generated);
        free(context);
        ml_transformer_free(&model);
        return ML_STATUS_ERROR;
    }
    context_length = prompt_length < (size_t)model.config.max_seq_len
                         ? prompt_length : (size_t)model.config.max_seq_len;
    memcpy(context, prompt + prompt_length - context_length, context_length);
    status = ml_transformer_kv_cache_init(&cache, &model);
    if (status == ML_STATUS_OK) {
        size_t prompt_position;
        ++local_stats.workspace_initializations;
        for (prompt_position = 0u; prompt_position < context_length;
             ++prompt_position) {
            status = ml_transformer_kv_cache_append(&cache, &model,
                                                    context[prompt_position],
                                                    next_logits);
            if (status != ML_STATUS_OK) break;
            ++local_stats.cache_prefill_tokens;
        }
    }
    produced = 0u;
    while (status == ML_STATUS_OK && produced < (size_t)config->steps) {
        int token;
        int rolled;

        status = transformer_select_token(next_logits, config->temp, config->topk,
                                          &rng, &token);
        if (status != ML_STATUS_OK) break;
        generated[produced++] = (uint8_t)token;
        rolled = context_length == (size_t)model.config.max_seq_len;
        status = ml_transformer_roll_context(context, &context_length,
                                             (size_t)model.config.max_seq_len,
                                             (uint8_t)token);
        if (status != ML_STATUS_OK || produced == (size_t)config->steps) break;
        ++local_stats.workspace_reuses;
        if (rolled) {
            size_t prefill_position;
            status = ml_transformer_kv_cache_reset(&cache, &model);
            if (status != ML_STATUS_OK) break;
            ++local_stats.cache_resets;
            for (prefill_position = 0u; prefill_position < context_length;
                 ++prefill_position) {
                status = ml_transformer_kv_cache_append(&cache, &model,
                                                        context[prefill_position],
                                                        next_logits);
                if (status != ML_STATUS_OK) break;
                ++local_stats.cache_prefill_tokens;
            }
        } else {
            status = ml_transformer_kv_cache_append(&cache, &model, (uint8_t)token,
                                                    next_logits);
            if (status == ML_STATUS_OK) ++local_stats.cache_incremental_tokens;
        }
    }
    if (status == ML_STATUS_OK) {
        memcpy(output, generated, produced);
        *out_count = produced;
        if (stats != NULL) *stats = local_stats;
    }
    free(generated);
    free(context);
    ml_transformer_kv_cache_free(&cache);
    ml_transformer_free(&model);
    return status;
}

ml_status ml_transformer_generate_bytes(const ml_cli_config* config,
                                        const uint8_t* prompt,
                                        size_t prompt_length,
                                        uint8_t* output,
                                        size_t output_capacity,
                                        size_t* out_count) {
    return ml_transformer_generate_bytes_with_stats(
        config, prompt, prompt_length, output, output_capacity, out_count, NULL);
}

ml_status ml_transformer_generate(const ml_cli_config* config,
                                  uint8_t* output,
                                  size_t output_capacity,
                                  size_t* out_count) {
    if (config == NULL || config->prompt == NULL) return ML_STATUS_INVALID_ARGUMENT;
    return ml_transformer_generate_bytes(config, (const uint8_t*)config->prompt,
                                         strlen(config->prompt), output,
                                         output_capacity, out_count);
}
