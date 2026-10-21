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

ml_status ml_transformer_generate_bytes_with_stats(
    const ml_cli_config* config,
    const uint8_t* prompt,
    size_t prompt_length,
    uint8_t* output,
    size_t output_capacity,
    size_t* out_count,
    ml_transformer_infer_stats* stats) {
    ml_transformer model;
    ml_transformer_workspace workspace;
    ml_transformer_infer_stats local_stats = { 0u, 0u };
    ml_rng rng;
    uint8_t* context;
    uint8_t* generated;
    size_t context_length;
    size_t produced;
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
    ml_transformer_workspace_set_empty(&workspace);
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
    produced = 0u;
    status = ML_STATUS_OK;
    while (produced < (size_t)config->steps) {
        mat_t final_logits;
        int token;

        if (workspace.sequence_length != (int)context_length) {
            ml_transformer_workspace_free(&workspace);
            if (ml_transformer_workspace_init(&workspace, &model.config, 1,
                                              (int)context_length) != ML_STATUS_OK) {
                status = ML_STATUS_ERROR;
                break;
            }
            ++local_stats.workspace_initializations;
        } else {
            if (ml_transformer_workspace_reset(&workspace) != ML_STATUS_OK) {
                status = ML_STATUS_ERROR;
                break;
            }
            ++local_stats.workspace_reuses;
        }
        if (
            ml_transformer_forward(&model, context, context_length, 1,
                                   (int)context_length, workspace.logits,
                                   &workspace) != ML_STATUS_OK) {
            status = ML_STATUS_ERROR;
            break;
        }
        final_logits.data = workspace.logits.data +
                            (context_length - 1u) * ML_TRANSFORMER_VOCAB_SIZE;
        final_logits.rows = 1;
        final_logits.cols = ML_TRANSFORMER_VOCAB_SIZE;
        status = transformer_select_token(final_logits, config->temp, config->topk,
                                          &rng, &token);
        if (status != ML_STATUS_OK) break;
        generated[produced++] = (uint8_t)token;
        status = ml_transformer_roll_context(context, &context_length,
                                             (size_t)model.config.max_seq_len,
                                             (uint8_t)token);
        if (status != ML_STATUS_OK) break;
    }
    if (status == ML_STATUS_OK) {
        memcpy(output, generated, produced);
        *out_count = produced;
        if (stats != NULL) *stats = local_stats;
    }
    free(generated);
    free(context);
    ml_transformer_workspace_free(&workspace);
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
