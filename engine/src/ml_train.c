#include "ml_train.h"

#include <stdint.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>

#include "ml_console.h"
#include "ml_dataset_pipeline.h"

#define ML_TRAIN_EVAL_SEED_TAG 0x9E3779B9u

static int ml_train_memory_ranges_overlap(const void* a, size_t a_bytes,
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

/* Called only after model validity establishes overflow-safe dimensions.
 * Use those dimensions for Adam buffers too, rather than trusting their
 * independently stored shapes. NULL buffers in SGD contexts are skipped. */
static int ml_train_storage_is_disjoint(const ml_train_context* tc, const void* ptr, size_t bytes) {
    const f32* matrices[] = {
        tc->model.embedding.data, tc->adam.m_embedding.data, tc->adam.v_embedding.data,
        tc->model.w1.data, tc->adam.m_w1.data, tc->adam.v_w1.data,
        tc->model.w2.data, tc->adam.m_w2.data, tc->adam.v_w2.data
    };
    const size_t counts[] = {
        (size_t)tc->model.embedding.rows * (size_t)tc->model.embedding.cols,
        (size_t)tc->model.w1.rows * (size_t)tc->model.w1.cols,
        (size_t)tc->model.w2.rows * (size_t)tc->model.w2.cols
    };
    const f32* biases[] = {tc->model.b1, tc->adam.m_b1, tc->adam.v_b1,
                           tc->model.b2, tc->adam.m_b2, tc->adam.v_b2};
    size_t i;
    if (ml_train_memory_ranges_overlap(ptr, bytes, tc, sizeof(*tc)) ||
        ml_train_memory_ranges_overlap(ptr, bytes, tc->dataset.tokens, tc->dataset.n)) {
        return 0;
    }
    for (i = 0; i < 9u; ++i) {
        if (ml_train_memory_ranges_overlap(ptr, bytes, matrices[i], counts[i / 3u] * sizeof(f32))) {
            return 0;
        }
    }
    for (i = 0; i < 6u; ++i) {
        const size_t count = i < 3u ? (size_t)tc->model.h_dim : ML_MODEL_VOCAB_SIZE;
        if (ml_train_memory_ranges_overlap(ptr, bytes, biases[i], count * sizeof(f32))) {
            return 0;
        }
    }
    return 1;
}

static int ml_train_output_is_disjoint(const ml_train_context* tc, const ml_cli_config* cfg,
                                      const f32* output) {
    return ml_train_storage_is_disjoint(tc, output, sizeof(*output)) &&
           ml_train_storage_is_disjoint(tc, cfg, sizeof(*cfg)) &&
           !ml_train_memory_ranges_overlap(output, sizeof(*output), cfg, sizeof(*cfg));
}

static int checkpoint_file_exists(const char* path) {
    FILE* file;

    if (path == NULL) {
        return 0;
    }

    file = fopen(path, "rb");
    if (file == NULL) {
        return errno == ENOENT ? 0 : -1;
    }

    if (fclose(file) != 0) {
        return -1;
    }
    return 1;
}

static ml_status ml_train_load_dataset(top_dataset* dataset,
                                       const ml_cli_config* config) {
    ml_dataset_manifest_record* records = NULL;
    size_t record_count = 0u;
    ml_status status;
    if (dataset == NULL || config == NULL ||
        ((config->data_path == NULL) == (config->manifest_path == NULL))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (config->manifest_path == NULL) {
        status = top_dataset_load_bytes(dataset, config->data_path);
        if (status == ML_STATUS_OK) {
            status = top_dataset_split(dataset,
                                       ML_TRAIN_DEFAULT_TRAIN_FRACTION);
        }
        return status;
    }
    status = ml_dataset_manifest_load_alloc(config->manifest_path, &records,
                                            &record_count);
    if (status == ML_STATUS_OK) {
        status = ml_dataset_materialize_top_dataset(records, record_count,
                                                    dataset);
    }
    ml_dataset_manifest_records_free(records);
    return status;
}

void ml_train_context_set_empty(ml_train_context* tc) {
    if (tc == NULL) {
        return;
    }

    top_dataset_set_empty(&tc->dataset);
    ml_rng_reset(&tc->train_rng);
    ml_rng_reset(&tc->eval_rng);
    ml_model_set_empty(&tc->model);
    ml_adam_state_set_empty(&tc->adam);
    tc->checkpoint_saves = 0;
    tc->checkpoint_save_failures = 0;
    tc->completed_steps = 0;
}

ml_status ml_train_setup(ml_train_context* tc, const ml_cli_config* cfg) {
    int checkpoint_exists;
    void* extension = NULL;
    size_t extension_bytes = 0;
    ml_status status;
    if (tc == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (cfg != NULL &&
        ml_train_memory_ranges_overlap(tc, sizeof(*tc), cfg, sizeof(*cfg))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ml_train_context_set_empty(tc);

    if (cfg == NULL ||
        ((cfg->data_path == NULL) == (cfg->manifest_path == NULL))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (cfg->ctx <= 0 || cfg->d_embed <= 0 || cfg->h_dim <= 0 ||
        cfg->seed == 0 || cfg->seed > UINT32_MAX ||
        ml_cli_validate_training_numeric(cfg) != ML_STATUS_OK) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    status = ml_train_load_dataset(&tc->dataset, cfg);
    if (status != ML_STATUS_OK) {
        ml_train_context_free(tc);
        return status;
    }

    if (!ml_rng_seed(&tc->train_rng, (uint32_t)cfg->seed) ||
        !ml_rng_seed(&tc->eval_rng, (uint32_t)cfg->seed ^ ML_TRAIN_EVAL_SEED_TAG)) {
        ml_train_context_free(tc);
        return ML_STATUS_ERROR;
    }

    checkpoint_exists = checkpoint_file_exists(cfg->ckpt_path);
    if (checkpoint_exists < 0) {
        ml_train_context_free(tc);
        return ML_STATUS_IO_ERROR;
    }
    if (cfg->mode == ML_CLI_MODE_TEST && !checkpoint_exists) {
        ml_train_context_free(tc);
        return ML_STATUS_IO_ERROR;
    }
    if (checkpoint_exists) {
        if (ml_model_load_checkpoint_extended(&tc->model, cfg->ckpt_path, &extension, &extension_bytes) != ML_STATUS_OK) {
            ml_train_context_free(tc);
            return ML_STATUS_ERROR;
        }

        if (tc->model.ctx != cfg->ctx || tc->model.d_embed != cfg->d_embed ||
            tc->model.h_dim != cfg->h_dim) {
            free(extension);
            ml_train_context_free(tc);
            return ML_STATUS_INVALID_ARGUMENT;
        }
    } else {
        if (ml_model_init(&tc->model, cfg->ctx, cfg->d_embed, cfg->h_dim,
                          &tc->train_rng) != ML_STATUS_OK) {
            ml_train_context_free(tc);
            return ML_STATUS_ERROR;
        }
    }

    if (cfg->optimizer == ML_CLI_OPTIMIZER_ADAM) {
        if (ml_adam_state_alloc(&tc->adam, &tc->model) != ML_STATUS_OK) {
            free(extension);
            ml_train_context_free(tc);
            return ML_STATUS_ERROR;
        }
    }

    if (extension_bytes != 0) {
        const ml_status restore_status = ml_train_restore_checkpoint(tc, cfg, extension, extension_bytes);
        free(extension);
        if (restore_status != ML_STATUS_OK) {
            ml_train_context_free(tc);
            return restore_status;
        }
    } else if (checkpoint_exists) {
        fprintf(stderr, "Warning: model-only checkpoint loaded as a warm start; optimizer, RNG and progress restart.\n");
    }
    return ML_STATUS_OK;
}

void ml_train_context_free(ml_train_context* tc) {
    if (tc == NULL) {
        return;
    }

    top_dataset_free(&tc->dataset);
    ml_model_free(&tc->model);
    ml_rng_reset(&tc->train_rng);
    ml_rng_reset(&tc->eval_rng);
    ml_adam_state_free(&tc->adam);
    tc->checkpoint_saves = 0;
    tc->checkpoint_save_failures = 0;
    tc->completed_steps = 0;
}

static ml_status ml_train_partition_loss(ml_train_context* tc,
                                         const ml_cli_config* cfg,
                                         top_dataset_partition partition,
                                         f32* out_loss) {
    top_batch_u8 batch;
    ml_model_activations act;
    ml_status status;

    if (tc == NULL || cfg == NULL || out_loss == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_model_is_valid(&tc->model)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_train_output_is_disjoint(tc, cfg, out_loss) ||
        cfg->batch <= 0 || cfg->ctx != tc->model.ctx) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    top_batch_set_empty(&batch);
    if (top_batch_alloc(&batch, cfg->batch, cfg->ctx) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_activations_alloc(&act, &tc->model, cfg->batch) != ML_STATUS_OK) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }

    status = top_dataset_sample_batch_from_partition(&tc->dataset,
                                                     &tc->eval_rng,
                                                     partition, &batch);

    if (status == ML_STATUS_OK) {
        status = ml_model_forward(&tc->model, batch.x, &act);
    }

    if (status == ML_STATUS_OK) {
        status = mat_softmax_rowwise_inplace(act.logits);
    }

    if (status == ML_STATUS_OK) {
        status = mat_cross_entropy_loss_from_probs(act.logits, batch.y,
                                                   (size_t)cfg->batch,
                                                   out_loss);
    }

    top_batch_free(&batch);
    ml_model_activations_free(&act);

    return status;
}

ml_status ml_train_eval_loss(ml_train_context* tc, const ml_cli_config* cfg,
                             f32* out_val_loss) {
    return ml_train_partition_loss(tc, cfg, TOP_DATASET_PARTITION_VALIDATION,
                                   out_val_loss);
}

ml_status ml_train_test_loss(ml_train_context* tc, const ml_cli_config* cfg,
                             f32* out_test_loss) {
    return ml_train_partition_loss(tc, cfg, TOP_DATASET_PARTITION_TEST,
                                   out_test_loss);
}

ml_status ml_train_run(ml_train_context* tc, const ml_cli_config* cfg, f32* out_loss) {
    top_batch_u8 batch;
    ml_model_activations act;
    ml_model_gradients grad;
    ml_status status;
    int step;
    f32 loss;

    if (tc == NULL || cfg == NULL || out_loss == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_model_is_valid(&tc->model)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_train_output_is_disjoint(tc, cfg, out_loss) ||
        cfg->steps <= 0 || cfg->batch <= 0 ||
        tc->completed_steps > UINT64_MAX - (uint64_t)cfg->steps ||
        ml_cli_validate_training_numeric(cfg) != ML_STATUS_OK) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (cfg->ctx != tc->model.ctx) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    tc->checkpoint_saves = 0;
    tc->checkpoint_save_failures = 0;

    top_batch_set_empty(&batch);
    if (top_batch_alloc(&batch, cfg->batch, cfg->ctx) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_activations_alloc(&act, &tc->model, cfg->batch) != ML_STATUS_OK) {
        top_batch_free(&batch);
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &tc->model) != ML_STATUS_OK) {
        top_batch_free(&batch);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    loss = 0.0f;
    status = ML_STATUS_OK;

    for (step = 0; step < cfg->steps; ++step) {
        status = top_dataset_sample_batch(&tc->dataset, &tc->train_rng, 1, &batch);
        if (status != ML_STATUS_OK) {
            break;
        }

        status = ml_model_forward(&tc->model, batch.x, &act);
        if (status != ML_STATUS_OK) {
            break;
        }

        status = ml_model_backward(&tc->model, &act, batch.x, batch.y, &grad, &loss);
        if (status != ML_STATUS_OK) {
            break;
        }

        if (cfg->optimizer == ML_CLI_OPTIMIZER_ADAM) {
            status = ml_model_apply_gradients_adam(&tc->model, &grad, &tc->adam,
                                                   (f32)cfg->lr, (f32)cfg->beta1,
                                                   (f32)cfg->beta2, (f32)cfg->eps);
        } else {
            status = ml_model_apply_gradients(&tc->model, &grad, (f32)cfg->lr);
        }
        if (status != ML_STATUS_OK) {
            break;
        }

        ++tc->completed_steps;
        if (cfg->eval_every > 0 && tc->completed_steps % (uint64_t)cfg->eval_every == 0) {
            f32 val_loss;

            /* Eval reporting is diagnostic, not fatal: an eval failure
             * (e.g. empty validation split) should not abort training. */
            const ml_status eval_status = ml_train_eval_loss(tc, cfg, &val_loss);
            if (eval_status == ML_STATUS_OK) {
                ml_print_separator();
                printf("global step %" PRIu64 " (run %d/%d) | train_loss %.6f | val_loss %.6f\n",
                      tc->completed_steps, step + 1, cfg->steps, (double)loss, (double)val_loss);
                ml_print_separator();
            } else {
                fprintf(stderr, "Warning: validation failed at step %" PRIu64 ": %s\n",
                        tc->completed_steps, ml_status_to_string(eval_status));
            }
        }

        if (cfg->ckpt_path != NULL && cfg->save_every > 0 && tc->completed_steps % (uint64_t)cfg->save_every == 0) {
            const ml_status save_status = ml_train_save_checkpoint(tc, cfg, cfg->ckpt_path);
            /* Continue training, but expose persistence failure to callers. */
            if (save_status == ML_STATUS_OK) {
                ++tc->checkpoint_saves;
                printf("Saved checkpoint at step %" PRIu64 " to %s\n", tc->completed_steps, cfg->ckpt_path);
            } else {
                ++tc->checkpoint_save_failures;
                fprintf(stderr, "Warning: checkpoint save failed at step %" PRIu64 " to %s: %s\n",
                        tc->completed_steps, cfg->ckpt_path, ml_status_to_string(save_status));
            }
        }
    }

    top_batch_free(&batch);
    ml_model_activations_free(&act);
    ml_model_gradients_free(&grad);

    if (status != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    *out_loss = loss;
    return ML_STATUS_OK;
}
