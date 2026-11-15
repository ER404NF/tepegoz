#include "ml_transformer_train.h"

#include "ml_transformer_checkpoint.h"
#include "ml_dataset_pipeline.h"

#include <math.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ML_TRANSFORMER_TRAIN_FRACTION 0.9
#define ML_TRANSFORMER_TRAIN_STREAM_TAG UINT32_C(0xA341316C)
#define ML_TRANSFORMER_EVAL_STREAM_TAG UINT32_C(0xC8013EA4)

void ml_transformer_train_context_set_empty(ml_transformer_train_context* context) {
    if (context == NULL) return;
    memset(context, 0, sizeof(*context));
}

static int ml_transformer_training_config_valid(const ml_cli_config* config) {
    return config != NULL && config->arch == ML_CLI_ARCH_TRANSFORMER &&
           ((config->data_path == NULL) !=
            (config->manifest_path == NULL)) && config->seed > 0u &&
           config->seed <= UINT32_MAX && config->batch > 0 && config->steps > 0 &&
           config->n_layers > 0 && config->n_heads > 0 && config->d_model > 0 &&
           config->d_model % config->n_heads == 0 && config->d_ff > 0 &&
           config->max_seq_len > 0 && isfinite(config->lr) && config->lr > 0.0 &&
           ml_cli_validate_training_numeric(config) == ML_STATUS_OK;
}

static int ml_transformer_train_context_is_empty(
    const ml_transformer_train_context* context) {
    ml_transformer_train_context empty;
    if (context == NULL) return 0;
    memset(&empty, 0, sizeof(empty));
    return memcmp(context, &empty, sizeof(empty)) == 0;
}

static int ml_transformer_rng_is_valid(const ml_rng* rng) {
    return rng != NULL && rng->is_seeded == 1 && rng->state != 0u &&
           rng->initial_seed != 0u;
}

static int ml_transformer_train_context_is_valid(
    const ml_transformer_train_context* context) {
    size_t rows;
    int adam_is_empty;
    ml_transformer_adam_state empty_adam;

    if (context == NULL || !top_dataset_is_valid(&context->dataset) ||
        context->dataset.tokens == NULL ||
        context->dataset.n == 0u || context->dataset.train_n == 0u ||
        context->dataset.val_n == 0u ||
        context->dataset.train_n > context->dataset.n ||
        context->dataset.val_n > context->dataset.n - context->dataset.train_n ||
        context->dataset.test_n != context->dataset.n -
                                       context->dataset.train_n -
                                       context->dataset.val_n ||
        !ml_transformer_rng_is_valid(&context->train_rng) ||
        !ml_transformer_rng_is_valid(&context->eval_rng) ||
        !ml_transformer_is_valid(&context->model) ||
        !ml_transformer_gradients_is_valid(&context->gradients,
                                           &context->model) ||
        !ml_transformer_workspace_is_valid(&context->workspace) ||
        context->workspace.config.d_model != context->model.config.d_model ||
        context->workspace.config.d_ff != context->model.config.d_ff ||
        context->workspace.config.n_layers != context->model.config.n_layers ||
        context->workspace.config.n_heads != context->model.config.n_heads ||
        context->workspace.config.max_seq_len !=
            context->model.config.max_seq_len ||
        context->workspace.batch_size <= 0 ||
        context->workspace.sequence_length <= 0 ||
        (size_t)context->workspace.batch_size >
            SIZE_MAX / (size_t)context->workspace.sequence_length) {
        return 0;
    }
    rows = (size_t)context->workspace.batch_size *
           (size_t)context->workspace.sequence_length;
    if (context->batch_tokens == NULL || context->batch_targets == NULL ||
        context->batch_token_count != rows || context->dlogits.data == NULL ||
        context->dlogits.rows != (int)rows ||
        context->dlogits.cols != ML_TRANSFORMER_VOCAB_SIZE) {
        return 0;
    }
    memset(&empty_adam, 0, sizeof(empty_adam));
    adam_is_empty = memcmp(&context->adam, &empty_adam, sizeof(empty_adam)) == 0;
    return adam_is_empty ||
           ml_transformer_adam_is_valid(&context->adam, &context->model);
}

void ml_transformer_train_context_free(ml_transformer_train_context* context) {
    if (context == NULL) return;
    free(context->batch_tokens);
    free(context->batch_targets);
    mat_free(&context->dlogits);
    ml_transformer_workspace_free(&context->workspace);
    ml_transformer_adam_free(&context->adam);
    ml_transformer_gradients_free(&context->gradients);
    ml_transformer_free(&context->model);
    top_dataset_free(&context->dataset);
    ml_transformer_train_context_set_empty(context);
}

static ml_status ml_transformer_load_dataset(
    top_dataset* dataset,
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
                                       ML_TRANSFORMER_TRAIN_FRACTION);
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

ml_status ml_transformer_train_setup(ml_transformer_train_context* context,
                                     const ml_cli_config* config) {
    ml_transformer_train_context replacement;
    ml_transformer_config model_config;
    size_t rows;
    ml_status result = ML_STATUS_ERROR;

    if (context == NULL ||
        (!ml_transformer_train_context_is_empty(context) &&
         !ml_transformer_train_context_is_valid(context))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (!ml_transformer_training_config_valid(config) ||
        (size_t)config->batch > SIZE_MAX / (size_t)config->max_seq_len) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    ml_transformer_train_context_set_empty(&replacement);
    rows = (size_t)config->batch * (size_t)config->max_seq_len;
    model_config.d_model = config->d_model;
    model_config.d_ff = config->d_ff;
    model_config.n_layers = config->n_layers;
    model_config.max_seq_len = config->max_seq_len;
    model_config.n_heads = config->n_heads;
    top_dataset_set_empty(&replacement.dataset);
    ml_transformer_set_empty(&replacement.model);
    ml_transformer_gradients_set_empty(&replacement.gradients);
    ml_transformer_adam_set_empty(&replacement.adam);
    ml_transformer_workspace_set_empty(&replacement.workspace);
    if (ml_transformer_load_dataset(&replacement.dataset, config) != ML_STATUS_OK ||
        !ml_rng_seed(&replacement.train_rng,
                     (uint32_t)config->seed ^ ML_TRANSFORMER_TRAIN_STREAM_TAG) ||
        !ml_rng_seed(&replacement.eval_rng,
                     (uint32_t)config->seed ^ ML_TRANSFORMER_EVAL_STREAM_TAG) ||
        ml_transformer_init(&replacement.model, &model_config,
                            (uint32_t)config->seed) != ML_STATUS_OK ||
        ml_transformer_gradients_init(&replacement.gradients, &model_config) != ML_STATUS_OK ||
        ml_transformer_workspace_init(&replacement.workspace, &model_config,
                                      config->batch, config->max_seq_len) != ML_STATUS_OK) {
        goto fail;
    }
    if (config->optimizer == ML_CLI_OPTIMIZER_ADAM &&
        ml_transformer_adam_init(&replacement.adam, &model_config) != ML_STATUS_OK) {
        goto fail;
    }
    replacement.batch_tokens = (uint8_t*)calloc(rows, sizeof(uint8_t));
    replacement.batch_targets = (uint8_t*)calloc(rows, sizeof(uint8_t));
    replacement.dlogits = mat_alloc((int)rows, ML_TRANSFORMER_VOCAB_SIZE);
    if (replacement.batch_tokens == NULL || replacement.batch_targets == NULL ||
        replacement.dlogits.data == NULL) {
        goto fail;
    }
    replacement.batch_token_count = rows;
    if (config->ckpt_path != NULL) {
        FILE* probe = fopen(config->ckpt_path, "rb");
        if (probe != NULL) {
            if (fclose(probe) != 0 ||
                ml_transformer_checkpoint_load(&replacement, config,
                                               config->ckpt_path) != ML_STATUS_OK) {
                result = ML_STATUS_IO_ERROR;
                goto fail;
            }
        } else if (errno != ENOENT || config->mode == ML_CLI_MODE_TEST) {
            result = ML_STATUS_IO_ERROR;
            goto fail;
        }
    }
    ml_transformer_train_context_free(context);
    *context = replacement;
    return ML_STATUS_OK;

fail:
    ml_transformer_train_context_free(&replacement);
    return result;
}

static int ml_transformer_uniform_index(ml_rng* rng, size_t count, size_t* out) {
    uint32_t value;
    const uint64_t range = UINT64_C(1) << 32;
    const uint64_t limit = range - range % (uint64_t)count;

    if (count == 0u || count > UINT32_MAX || out == NULL) return 0;
    do {
        if (!ml_rng_next_u32(rng, &value)) return 0;
    } while ((uint64_t)value >= limit);
    *out = (size_t)((uint64_t)value % (uint64_t)count);
    return 1;
}

static ml_status ml_transformer_sample_sequences(ml_transformer_train_context* context,
                                                 top_dataset_partition partition) {
    size_t split_start;
    size_t split_count;
    const size_t sequence = (size_t)context->workspace.sequence_length;
    ml_rng* rng;
    size_t starts;
    int b;

    if (partition == TOP_DATASET_PARTITION_TRAIN) {
        split_start = 0u;
        split_count = context->dataset.train_n;
        rng = &context->train_rng;
    } else if (partition == TOP_DATASET_PARTITION_VALIDATION) {
        split_start = context->dataset.train_n;
        split_count = context->dataset.val_n;
        rng = &context->eval_rng;
    } else if (partition == TOP_DATASET_PARTITION_TEST) {
        split_start = context->dataset.train_n + context->dataset.val_n;
        split_count = context->dataset.test_n;
        rng = &context->eval_rng;
    } else {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    starts = split_count > sequence ? split_count - sequence : 0u;

    if (starts == 0u || starts > UINT32_MAX) return ML_STATUS_INVALID_ARGUMENT;
    for (b = 0; b < context->workspace.batch_size; ++b) {
        size_t offset;
        size_t p;
        if (!ml_transformer_uniform_index(rng, starts, &offset)) return ML_STATUS_ERROR;
        offset += split_start;
        for (p = 0; p < sequence; ++p) {
            const size_t row = (size_t)b * sequence + p;
            context->batch_tokens[row] = context->dataset.tokens[offset + p];
            context->batch_targets[row] = context->dataset.tokens[offset + p + 1u];
        }
    }
    return ML_STATUS_OK;
}

static ml_status ml_transformer_batch_loss(ml_transformer_train_context* context,
                                           top_dataset_partition partition,
                                           f32* out_loss,
                                           int backward) {
    ml_status status;

    status = ml_transformer_sample_sequences(context, partition);
    if (status == ML_STATUS_OK) {
        status = ml_transformer_forward(&context->model, context->batch_tokens,
                                        context->batch_token_count,
                                        context->workspace.batch_size,
                                        context->workspace.sequence_length,
                                        context->workspace.logits,
                                        &context->workspace);
    }
    if (status == ML_STATUS_OK) {
        status = mat_softmax_rowwise_inplace(context->workspace.logits);
    }
    if (status == ML_STATUS_OK) {
        status = mat_cross_entropy_loss_from_probs(context->workspace.logits,
                                                   context->batch_targets,
                                                   context->batch_token_count,
                                                   out_loss);
    }
    if (status == ML_STATUS_OK && backward) {
        status = mat_softmax_cross_entropy_backward(context->workspace.logits,
                                                    context->batch_targets,
                                                    context->batch_token_count,
                                                    context->dlogits);
    }
    if (status == ML_STATUS_OK && backward) {
        status = ml_transformer_backward(&context->model, context->batch_tokens,
                                         context->batch_token_count,
                                         context->dlogits, &context->workspace,
                                         &context->gradients);
    }
    return status;
}

ml_status ml_transformer_train_step(ml_transformer_train_context* context,
                                    const ml_cli_config* config,
                                    f32* out_loss) {
    ml_status status;

    if (context == NULL || out_loss == NULL ||
        !ml_transformer_training_config_valid(config) ||
        !ml_transformer_is_valid(&context->model) ||
        context->batch_token_count != (size_t)config->batch *
                                      (size_t)config->max_seq_len) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = ml_transformer_batch_loss(context, TOP_DATASET_PARTITION_TRAIN,
                                       out_loss, 1);
    if (status != ML_STATUS_OK) return status;
    if (config->optimizer == ML_CLI_OPTIMIZER_ADAM) {
        status = ml_transformer_apply_adam(&context->model, &context->gradients,
                                           &context->adam, (f32)config->lr,
                                           (f32)config->beta1, (f32)config->beta2,
                                           (f32)config->eps);
    } else {
        status = ml_transformer_apply_sgd(&context->model, &context->gradients,
                                          (f32)config->lr);
    }
    if (status == ML_STATUS_OK) context->completed_steps++;
    return status;
}

ml_status ml_transformer_eval_loss(ml_transformer_train_context* context,
                                   const ml_cli_config* config,
                                   f32* out_loss) {
    if (context == NULL || out_loss == NULL ||
        !ml_transformer_training_config_valid(config)) return ML_STATUS_INVALID_ARGUMENT;
    return ml_transformer_batch_loss(context,
                                     TOP_DATASET_PARTITION_VALIDATION,
                                     out_loss, 0);
}

ml_status ml_transformer_test_loss(ml_transformer_train_context* context,
                                   const ml_cli_config* config,
                                   f32* out_loss) {
    if (context == NULL || out_loss == NULL ||
        !ml_transformer_training_config_valid(config)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    return ml_transformer_batch_loss(context, TOP_DATASET_PARTITION_TEST,
                                     out_loss, 0);
}

ml_status ml_transformer_train_run(ml_transformer_train_context* context,
                                   const ml_cli_config* config,
                                   f32* out_loss) {
    int step;
    ml_status status = ML_STATUS_OK;

    if (context == NULL || out_loss == NULL ||
        !ml_transformer_training_config_valid(config)) return ML_STATUS_INVALID_ARGUMENT;
    context->checkpoint_saves = 0u;
    context->checkpoint_save_failures = 0u;
    for (step = 0; step < config->steps; ++step) {
        status = ml_transformer_train_step(context, config, out_loss);
        if (status != ML_STATUS_OK) return status;
        if (config->eval_every > 0 &&
            context->completed_steps % (uint64_t)config->eval_every == 0u) {
            f32 validation_loss;
            if (ml_transformer_eval_loss(context, config, &validation_loss) == ML_STATUS_OK) {
                printf("global step %llu | train_loss %.6f | val_loss %.6f\n",
                       (unsigned long long)context->completed_steps,
                       (double)*out_loss, (double)validation_loss);
            }
        }
        if (config->ckpt_path != NULL && config->save_every > 0 &&
            context->completed_steps % (uint64_t)config->save_every == 0u) {
            if (ml_transformer_checkpoint_save(context, config,
                                               config->ckpt_path) == ML_STATUS_OK) {
                context->checkpoint_saves++;
            } else {
                context->checkpoint_save_failures++;
            }
        }
    }
    return ML_STATUS_OK;
}
