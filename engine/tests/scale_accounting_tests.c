#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ml_dataset_manifest.h"
#include "ml_scale_accounting.h"
#include "ml_transformer_infer.h"

static int test_training_known_answer(void) {
    ml_scale_accounting_request request;
    ml_scale_memory_accounting result;
    size_t manifest_staging;
    size_t manifest_bytes;
    size_t persistent;
    size_t peak;

    memset(&request, 0, sizeof(request));
    request.config.d_model = 4;
    request.config.d_ff = 8;
    request.config.n_layers = 2;
    request.config.max_seq_len = 6;
    request.config.n_heads = 2;
    request.batch_size = 3;
    request.sequence_length = 5;
    request.storage_precision = ML_SCALE_PRECISION_FP32;
    request.mode = ML_SCALE_MODE_TRAINING;
    request.optimizer = ML_CLI_OPTIMIZER_ADAM;
    request.dataset_bytes = 1000u;
    request.manifest_record_count = 3u;

    if (ml_dataset_manifest_serialized_size(3u, &manifest_staging) !=
        ML_STATUS_OK) return 0;
    manifest_bytes = 3u * sizeof(ml_dataset_manifest_record);
    persistent = 10592u + 10592u + 21184u + 1000u + manifest_bytes;
    peak = persistent + 40590u + 2400u + manifest_staging + 32048u;

    return ml_scale_memory_account(&request, &result) == ML_STATUS_OK &&
           result.parameter_count == 2648u &&
           result.parameter_bytes == 10592u &&
           result.gradient_bytes == 10592u &&
           result.optimizer_state_bytes == 21184u &&
           result.activation_workspace_bytes == 40590u &&
           result.attention_bytes == 2400u &&
           result.kv_cache_bytes == 0u &&
           result.dataset_bytes == 1000u &&
           result.manifest_bytes == manifest_bytes &&
           result.manifest_staging_bytes == manifest_staging &&
           result.checkpoint_staging_bytes == 32048u &&
           result.checkpoint_file_bytes == 32068u &&
           result.total_persistent_bytes == persistent &&
           result.total_peak_estimated_bytes == peak;
}

static int test_precision_estimates(void) {
    ml_scale_accounting_request request;
    ml_scale_memory_accounting fp16;
    ml_scale_memory_accounting bf16;

    memset(&request, 0, sizeof(request));
    request.config.d_model = 4;
    request.config.d_ff = 8;
    request.config.n_layers = 2;
    request.config.max_seq_len = 6;
    request.config.n_heads = 2;
    request.batch_size = 3;
    request.sequence_length = 5;
    request.storage_precision = ML_SCALE_PRECISION_FP16;
    request.mode = ML_SCALE_MODE_TRAINING;
    request.optimizer = ML_CLI_OPTIMIZER_ADAM;
    if (ml_scale_memory_account(&request, &fp16) != ML_STATUS_OK) return 0;
    request.storage_precision = ML_SCALE_PRECISION_BF16;
    if (ml_scale_memory_account(&request, &bf16) != ML_STATUS_OK) return 0;

    return memcmp(&fp16, &bf16, sizeof(fp16)) == 0 &&
           fp16.parameter_bytes == 5296u &&
           fp16.gradient_bytes == 10592u &&
           fp16.optimizer_state_bytes == 21184u &&
           fp16.activation_workspace_bytes == 27990u &&
           fp16.attention_bytes == 1200u &&
           fp16.checkpoint_staging_bytes == 32048u;
}

static int test_inference_modes(void) {
    ml_scale_accounting_request request;
    ml_scale_memory_accounting full;
    ml_scale_memory_accounting cache;
    size_t cache_count = 0u;
    size_t cache_bytes = 0u;

    memset(&request, 0, sizeof(request));
    request.config.d_model = 4;
    request.config.d_ff = 8;
    request.config.n_layers = 2;
    request.config.max_seq_len = 6;
    request.config.n_heads = 2;
    request.batch_size = 1;
    request.sequence_length = 5;
    request.storage_precision = ML_SCALE_PRECISION_FP32;
    request.mode = ML_SCALE_MODE_INFERENCE_FULL_CONTEXT;
    if (ml_scale_memory_account(&request, &full) != ML_STATUS_OK) return 0;
    request.mode = ML_SCALE_MODE_INFERENCE_KV_CACHE;
    if (ml_scale_memory_account(&request, &cache) != ML_STATUS_OK ||
        ml_transformer_kv_cache_element_count(&request.config, &cache_count) !=
            ML_STATUS_OK ||
        ml_transformer_kv_cache_byte_size(&request.config, &cache_bytes) !=
            ML_STATUS_OK) return 0;

    return full.gradient_bytes == 0u && full.optimizer_state_bytes == 0u &&
           full.activation_workspace_bytes == 8400u &&
           full.attention_bytes == 800u && full.kv_cache_bytes == 0u &&
           cache_count == 402u && cache_bytes == 1608u &&
           cache.kv_cache_bytes == cache_bytes &&
           cache.activation_workspace_bytes == 0u &&
           cache.attention_bytes == 0u;
}

static int rejects_preserving_output(ml_scale_accounting_request* request) {
    ml_scale_memory_accounting output;
    ml_scale_memory_accounting before;
    memset(&output, 0xa5, sizeof(output));
    before = output;
    return ml_scale_memory_account(request, &output) != ML_STATUS_OK &&
           memcmp(&output, &before, sizeof(output)) == 0;
}

static int test_invalid_and_overflow(void) {
    ml_scale_accounting_request request;
    ml_scale_memory_accounting output;
    ml_scale_memory_accounting before;
    size_t preserved = 12345u;
    size_t preserved_bytes = 54321u;

    memset(&request, 0, sizeof(request));
    request.config.d_model = 4;
    request.config.d_ff = 8;
    request.config.n_layers = 2;
    request.config.max_seq_len = 6;
    request.config.n_heads = 2;
    request.batch_size = 1;
    request.sequence_length = 5;
    request.storage_precision = ML_SCALE_PRECISION_FP32;
    request.mode = ML_SCALE_MODE_TRAINING;
    request.optimizer = ML_CLI_OPTIMIZER_SGD;

    memset(&output, 0x5a, sizeof(output));
    before = output;
    if (ml_scale_memory_account(NULL, &output) == ML_STATUS_OK ||
        memcmp(&output, &before, sizeof(output)) != 0 ||
        ml_scale_memory_account(&request, NULL) == ML_STATUS_OK) return 0;

    request.sequence_length = 7;
    if (!rejects_preserving_output(&request)) {
        printf("invalid diagnostic: sequence bound\n");
        return 0;
    }
    request.sequence_length = 5;
    request.config.n_heads = 3;
    if (!rejects_preserving_output(&request)) {
        printf("invalid diagnostic: head divisibility\n");
        return 0;
    }
    request.config.n_heads = 2;
    request.storage_precision = (ml_scale_precision)99;
    if (!rejects_preserving_output(&request)) {
        printf("invalid diagnostic: precision enum\n");
        return 0;
    }
    request.storage_precision = ML_SCALE_PRECISION_FP32;
    request.optimizer = (ml_cli_optimizer)99;
    if (!rejects_preserving_output(&request)) {
        printf("invalid diagnostic: optimizer enum\n");
        return 0;
    }
    request.optimizer = ML_CLI_OPTIMIZER_SGD;
    request.dataset_bytes = SIZE_MAX;
    if (!rejects_preserving_output(&request)) {
        printf("invalid diagnostic: total overflow\n");
        return 0;
    }
    request.dataset_bytes = 0u;
    request.manifest_record_count = ML_DATASET_MANIFEST_MAX_RECORDS + 1u;
    if (!rejects_preserving_output(&request)) {
        printf("invalid diagnostic: manifest bound\n");
        return 0;
    }
    request.manifest_record_count = 0u;
    request.mode = ML_SCALE_MODE_INFERENCE_KV_CACHE;
    request.batch_size = 2;
    if (!rejects_preserving_output(&request)) {
        printf("invalid diagnostic: kv batch\n");
        return 0;
    }

    request.config.d_model = INT_MAX;
    request.config.d_ff = INT_MAX;
    request.config.n_layers = INT_MAX;
    request.config.max_seq_len = INT_MAX;
    request.config.n_heads = 1;
    if (ml_transformer_kv_cache_element_count(&request.config, &preserved) ==
            ML_STATUS_OK || preserved != 12345u ||
        ml_transformer_kv_cache_byte_size(&request.config, &preserved_bytes) ==
            ML_STATUS_OK || preserved_bytes != 54321u) {
        printf("invalid diagnostic: kv overflow (%zu)\n", preserved);
        return 0;
    }
    return 1;
}

int main(void) {
    const int known = test_training_known_answer();
    const int precision = test_precision_estimates();
    const int inference = test_inference_modes();
    const int invalid = test_invalid_and_overflow();

    printf("scale accounting known answer: %s\n", known ? "PASS" : "FAIL");
    printf("scale accounting precision estimates: %s\n",
           precision ? "PASS" : "FAIL");
    printf("scale accounting inference modes: %s\n",
           inference ? "PASS" : "FAIL");
    printf("scale accounting invalid and overflow: %s\n",
           invalid ? "PASS" : "FAIL");
    return known && precision && inference && invalid ? 0 : 1;
}
