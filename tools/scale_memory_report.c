#include <stdio.h>
#include <string.h>

#include "ml_scale_accounting.h"
#include "ml_transformer_checkpoint.h"

typedef struct {
    const char* name;
    ml_transformer_config config;
    int batch;
    int context;
} memory_case;

static const char* precision_name(ml_scale_precision precision) {
    if (precision == ML_SCALE_PRECISION_FP32) return "fp32";
    if (precision == ML_SCALE_PRECISION_FP16) return "fp16-estimate";
    return "bf16-estimate";
}

static const char* mode_name(ml_scale_mode mode) {
    if (mode == ML_SCALE_MODE_TRAINING) return "training-adam";
    if (mode == ML_SCALE_MODE_INFERENCE_FULL_CONTEXT) return "inference-full";
    return "inference-kv";
}

static int print_account(const memory_case* definition,
                         ml_scale_precision precision,
                         ml_scale_mode mode) {
    ml_scale_accounting_request request;
    ml_scale_memory_accounting result;
    memset(&request, 0, sizeof(request));
    request.config = definition->config;
    request.batch_size = mode == ML_SCALE_MODE_INFERENCE_KV_CACHE
                             ? 1 : definition->batch;
    request.sequence_length = definition->context;
    request.storage_precision = precision;
    request.mode = mode;
    request.optimizer = ML_CLI_OPTIMIZER_ADAM;
    if (ml_scale_memory_account(&request, &result) != ML_STATUS_OK) return 0;
    printf("%s,%s,%s,%d,%d,%d,%d,%d,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%s,%zu,%zu\n",
           definition->name, precision_name(precision), mode_name(mode),
           definition->config.n_layers, definition->config.n_heads,
           definition->config.d_model, definition->config.d_ff,
           definition->context, result.parameter_count,
           result.parameter_bytes, result.gradient_bytes,
           result.optimizer_state_bytes, result.activation_workspace_bytes,
           result.attention_bytes, result.kv_cache_bytes,
           result.checkpoint_file_bytes,
           result.parameter_count <= ML_TRANSFORMER_CHECKPOINT_MAX_PARAMETERS &&
                   result.checkpoint_file_bytes <=
                       ML_TRANSFORMER_CHECKPOINT_MAX_FILE_BYTES
               ? "yes" : "no",
           result.total_persistent_bytes,
           result.total_peak_estimated_bytes);
    return 1;
}

int main(void) {
    const memory_case cases[] = {
        { "oracle-1h1l", { 32, 128, 1, 64, 1 }, 2, 64 },
        { "development", { 128, 512, 6, 512, 8 }, 4, 512 },
        { "single-accelerator-pilot", { 768, 3072, 12, 2048, 12 }, 1, 2048 },
        { "multi-accelerator-pilot", { 2048, 8192, 24, 4096, 16 }, 1, 4096 },
        { "controlled-pretraining-candidate", { 4096, 16384, 32, 8192, 32 }, 1, 8192 }
    };
    size_t index;
    int ok = 1;
    printf("case,precision,mode,layers,heads,d_model,d_ff,context,parameters,parameter_bytes,gradient_bytes,optimizer_bytes,activation_workspace_bytes,attention_bytes,kv_cache_bytes,checkpoint_file_bytes,current_tezt_supported,persistent_bytes,peak_bytes\n");
    for (index = 0u; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        ok = ok && print_account(&cases[index], ML_SCALE_PRECISION_FP32,
                                 ML_SCALE_MODE_TRAINING);
        ok = ok && print_account(&cases[index], ML_SCALE_PRECISION_FP16,
                                 ML_SCALE_MODE_TRAINING);
        ok = ok && print_account(&cases[index], ML_SCALE_PRECISION_BF16,
                                 ML_SCALE_MODE_TRAINING);
        ok = ok && print_account(&cases[index], ML_SCALE_PRECISION_FP32,
                                 ML_SCALE_MODE_INFERENCE_FULL_CONTEXT);
        ok = ok && print_account(&cases[index], ML_SCALE_PRECISION_FP32,
                                 ML_SCALE_MODE_INFERENCE_KV_CACHE);
    }
    printf("SCALE0 MEMORY REPORT RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
