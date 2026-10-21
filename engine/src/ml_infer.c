#include "ml_infer.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ml_model.h"
#include "ml_rng.h"
#include "top_tensor.h"

static int ml_infer_memory_ranges_overlap(const void* a, size_t a_bytes,
                                          const void* b, size_t b_bytes) {
    const uintptr_t a_addr = (uintptr_t)a;
    const uintptr_t b_addr = (uintptr_t)b;
    return a_addr <= b_addr ? b_addr - a_addr < a_bytes : a_addr - b_addr < b_bytes;
}

/* Called after top-k has validated finite source logits and retained at
 * least one maximum per row. Center before dividing, avoiding an overflowing
 * reciprocal or a large common offset. Values below float range have zero
 * softmax mass and use the same -inf representation as the top-k mask. */
static void ml_infer_apply_temperature(mat_t logits, double temperature) {
    int r;
    int c;

    for (r = 0; r < logits.rows; ++r) {
        f32* row = &logits.data[(size_t)r * (size_t)logits.cols];
        f32 maximum = row[0];
        for (c = 1; c < logits.cols; ++c) {
            if (row[c] > maximum) {
                maximum = row[c];
            }
        }
        for (c = 0; c < logits.cols; ++c) {
            const double scaled = ((double)row[c] - (double)maximum) / temperature;
            row[c] = scaled < -(double)FLT_MAX ? -INFINITY : (f32)scaled;
        }
    }
}

ml_status ml_generate(const ml_cli_config* cfg, uint8_t* out_bytes, size_t out_capacity, size_t* out_count) {
    if (cfg == NULL || cfg->prompt == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    return ml_generate_bytes(cfg, (const uint8_t*)cfg->prompt, strlen(cfg->prompt),
                             out_bytes, out_capacity, out_count);
}

ml_status ml_generate_bytes(const ml_cli_config* cfg, const uint8_t* prompt_bytes,
                            size_t prompt_len, uint8_t* out_bytes,
                            size_t out_capacity, size_t* out_count) {
    ml_model model;
    ml_model_activations act;
    ml_rng rng;
    uint8_t* context_window;
    size_t step;
    ml_status status;

    if (cfg == NULL || cfg->ckpt_path == NULL || prompt_bytes == NULL ||
        out_bytes == NULL || out_count == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (cfg->steps <= 0 || !isfinite(cfg->temp) || !(cfg->temp > 0.0) ||
        cfg->topk < 0 || cfg->topk > ML_MODEL_VOCAB_SIZE ||
        cfg->seed == 0 || cfg->seed > UINT32_MAX) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (out_capacity < (size_t)cfg->steps) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (ml_infer_memory_ranges_overlap(out_bytes, (size_t)cfg->steps, out_count, sizeof(*out_count)) ||
        ml_infer_memory_ranges_overlap(out_bytes, (size_t)cfg->steps, cfg, sizeof(*cfg)) ||
        ml_infer_memory_ranges_overlap(out_count, sizeof(*out_count), cfg, sizeof(*cfg))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ml_model_set_empty(&model);
    if (ml_model_load_checkpoint(&model, cfg->ckpt_path) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (prompt_len < (size_t)model.ctx) {
        ml_model_free(&model);
        return ML_STATUS_INVALID_ARGUMENT;
    }

    context_window = (uint8_t*)malloc((size_t)model.ctx);
    if (context_window == NULL) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    {
        size_t i;
        const uint8_t* tail = prompt_bytes + (prompt_len - (size_t)model.ctx);

        for (i = 0; i < (size_t)model.ctx; ++i) {
            context_window[i] = (uint8_t)tail[i];
        }
    }

    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, (uint32_t)cfg->seed)) {
        free(context_window);
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_activations_alloc(&act, &model, 1) != ML_STATUS_OK) {
        free(context_window);
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    status = ML_STATUS_OK;

    for (step = 0; step < (size_t)cfg->steps; ++step) {
        int sampled = -1;

        status = ml_model_forward(&model, context_window, &act);
        if (status != ML_STATUS_OK) {
            break;
        }

        status = mat_topk_mask_inplace(act.logits, cfg->topk);
        if (status != ML_STATUS_OK) {
            break;
        }

        ml_infer_apply_temperature(act.logits, cfg->temp);

        status = mat_softmax_rowwise_inplace(act.logits);
        if (status != ML_STATUS_OK) {
            break;
        }

        status = mat_sample_row_multinomial(act.logits, 0, &rng, &sampled);
        if (status != ML_STATUS_OK) {
            break;
        }

        out_bytes[step] = (uint8_t)sampled;

        {
            int i;

            for (i = 0; i < model.ctx - 1; ++i) {
                context_window[i] = context_window[i + 1];
            }
            context_window[model.ctx - 1] = (uint8_t)sampled;
        }
    }

    ml_model_activations_free(&act);
    free(context_window);
    ml_model_free(&model);

    if (status != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    *out_count = (size_t)cfg->steps;
    return ML_STATUS_OK;
}
