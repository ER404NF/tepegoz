#include "ml_scale_accounting.h"

#include <stdint.h>
#include <string.h>

#include "ml_dataset_manifest.h"
#include "ml_transformer_infer.h"

#define ML_SCALE_CHECKPOINT_FIXED_BYTES 272u
#define ML_SCALE_CHECKPOINT_ENVELOPE_BYTES 20u

static int scale_checked_add(size_t left, size_t right, size_t* output) {
    if (output == NULL || left > SIZE_MAX - right) return 0;
    *output = left + right;
    return 1;
}

static int scale_checked_mul(size_t left, size_t right, size_t* output) {
    if (output == NULL || (left != 0u && right > SIZE_MAX / left)) return 0;
    *output = left * right;
    return 1;
}

static int scale_accumulate(size_t* total, size_t value) {
    size_t sum;
    if (total == NULL || !scale_checked_add(*total, value, &sum)) return 0;
    *total = sum;
    return 1;
}

static int scale_storage_bytes(ml_scale_precision precision,
                               size_t* output) {
    if (output == NULL) return 0;
    if (precision == ML_SCALE_PRECISION_FP32) {
        *output = sizeof(f32);
        return 1;
    }
    if (precision == ML_SCALE_PRECISION_FP16 ||
        precision == ML_SCALE_PRECISION_BF16) {
        *output = 2u;
        return 1;
    }
    return 0;
}

static int scale_attention_elements(const ml_scale_accounting_request* request,
                                    size_t* output) {
    size_t rows;
    size_t head_rows;
    size_t square_elements;
    size_t copies;

    if (request == NULL || output == NULL ||
        !scale_checked_mul((size_t)request->batch_size,
                           (size_t)request->sequence_length, &rows) ||
        !scale_checked_mul(rows, (size_t)request->config.n_heads, &head_rows) ||
        !scale_checked_mul(head_rows, (size_t)request->sequence_length,
                           &square_elements) ||
        !scale_checked_add((size_t)request->config.n_layers, 2u, &copies) ||
        !scale_checked_mul(square_elements, copies, output)) {
        return 0;
    }
    return 1;
}

static int scale_manifest_bytes(size_t record_count,
                                size_t* decoded_bytes,
                                size_t* staging_bytes) {
    size_t serialized_size;
    if (decoded_bytes == NULL || staging_bytes == NULL) return 0;
    if (record_count == 0u) {
        *decoded_bytes = 0u;
        *staging_bytes = 0u;
        return 1;
    }
    if (record_count > ML_DATASET_MANIFEST_MAX_RECORDS ||
        !scale_checked_mul(record_count, sizeof(ml_dataset_manifest_record),
                           decoded_bytes) ||
        ml_dataset_manifest_serialized_size(record_count, &serialized_size) !=
            ML_STATUS_OK) {
        return 0;
    }
    *staging_bytes = serialized_size;
    return 1;
}

ml_status ml_scale_memory_account(const ml_scale_accounting_request* request,
                                  ml_scale_memory_accounting* output) {
    ml_scale_memory_accounting result;
    size_t storage_bytes;
    size_t workspace_elements;
    size_t attention_elements;
    size_t non_attention_elements;
    size_t rows;
    size_t value;
    size_t copies;
    size_t persistent = 0u;
    size_t peak;

    memset(&result, 0, sizeof(result));
    if (request == NULL || output == NULL || request->batch_size <= 0 ||
        request->sequence_length <= 0 ||
        request->sequence_length > request->config.max_seq_len ||
        request->mode < ML_SCALE_MODE_TRAINING ||
        request->mode > ML_SCALE_MODE_INFERENCE_KV_CACHE ||
        !scale_storage_bytes(request->storage_precision, &storage_bytes) ||
        ml_transformer_config_param_count(&request->config,
                                          &result.parameter_count) !=
            ML_STATUS_OK ||
        !scale_checked_mul(result.parameter_count, storage_bytes,
                           &result.parameter_bytes) ||
        !scale_checked_mul((size_t)request->batch_size,
                           (size_t)request->sequence_length, &rows) ||
        !scale_manifest_bytes(request->manifest_record_count,
                              &result.manifest_bytes,
                              &result.manifest_staging_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    result.dataset_bytes = request->dataset_bytes;

    if (request->mode == ML_SCALE_MODE_TRAINING) {
        if (request->optimizer != ML_CLI_OPTIMIZER_SGD &&
            request->optimizer != ML_CLI_OPTIMIZER_ADAM) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        if (!scale_checked_mul(result.parameter_count, sizeof(f32),
                               &result.gradient_bytes)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        if (request->optimizer == ML_CLI_OPTIMIZER_ADAM) {
            if (!scale_checked_mul(result.gradient_bytes, 2u,
                                   &result.optimizer_state_bytes)) {
                return ML_STATUS_INVALID_ARGUMENT;
            }
            copies = 3u;
        } else {
            copies = 1u;
        }
        if (ml_transformer_workspace_element_count(&request->config,
                                                   request->batch_size,
                                                   request->sequence_length,
                                                   &workspace_elements) !=
                ML_STATUS_OK ||
            !scale_attention_elements(request, &attention_elements) ||
            attention_elements > workspace_elements ||
            !scale_checked_mul(attention_elements, storage_bytes,
                               &result.attention_bytes)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        non_attention_elements = workspace_elements - attention_elements;
        if (!scale_checked_mul(non_attention_elements, storage_bytes,
                               &result.activation_workspace_bytes) ||
            !scale_checked_mul(rows, ML_TRANSFORMER_VOCAB_SIZE, &value) ||
            !scale_checked_mul(value, sizeof(f32), &value) ||
            !scale_accumulate(&result.activation_workspace_bytes, value) ||
            !scale_checked_mul(rows, 2u, &value) ||
            !scale_accumulate(&result.activation_workspace_bytes, value) ||
            !scale_checked_mul(result.parameter_count, copies, &value) ||
            !scale_checked_mul(value, sizeof(f32), &value) ||
            !scale_checked_add(ML_SCALE_CHECKPOINT_FIXED_BYTES, value,
                               &result.checkpoint_staging_bytes) ||
            !scale_checked_add(result.checkpoint_staging_bytes,
                               ML_SCALE_CHECKPOINT_ENVELOPE_BYTES,
                               &result.checkpoint_file_bytes)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    } else if (request->mode == ML_SCALE_MODE_INFERENCE_FULL_CONTEXT) {
        if (ml_transformer_workspace_element_count(&request->config,
                                                   request->batch_size,
                                                   request->sequence_length,
                                                   &workspace_elements) !=
                ML_STATUS_OK ||
            !scale_attention_elements(request, &attention_elements) ||
            attention_elements > workspace_elements ||
            !scale_checked_mul(attention_elements, storage_bytes,
                               &result.attention_bytes) ||
            !scale_checked_mul(workspace_elements - attention_elements,
                               storage_bytes,
                               &result.activation_workspace_bytes)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    } else {
        size_t cache_elements;
        if (request->batch_size != 1 ||
            ml_transformer_kv_cache_element_count(&request->config,
                                                  &cache_elements) !=
                ML_STATUS_OK ||
            !scale_checked_mul(cache_elements, storage_bytes,
                               &result.kv_cache_bytes)) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    if (!scale_accumulate(&persistent, result.parameter_bytes) ||
        !scale_accumulate(&persistent, result.gradient_bytes) ||
        !scale_accumulate(&persistent, result.optimizer_state_bytes) ||
        !scale_accumulate(&persistent, result.kv_cache_bytes) ||
        !scale_accumulate(&persistent, result.dataset_bytes) ||
        !scale_accumulate(&persistent, result.manifest_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    peak = persistent;
    if (!scale_accumulate(&peak, result.activation_workspace_bytes) ||
        !scale_accumulate(&peak, result.attention_bytes) ||
        !scale_accumulate(&peak, result.manifest_staging_bytes) ||
        !scale_accumulate(&peak, result.checkpoint_staging_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    result.total_persistent_bytes = persistent;
    result.total_peak_estimated_bytes = peak;
    *output = result;
    return ML_STATUS_OK;
}
