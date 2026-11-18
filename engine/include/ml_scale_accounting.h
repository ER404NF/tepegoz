#ifndef ML_SCALE_ACCOUNTING_H
#define ML_SCALE_ACCOUNTING_H

#include <stddef.h>

#include "ml_cli.h"
#include "ml_status.h"
#include "ml_transformer.h"

typedef enum {
    ML_SCALE_PRECISION_FP32 = 0,
    ML_SCALE_PRECISION_FP16 = 1,
    ML_SCALE_PRECISION_BF16 = 2
} ml_scale_precision;

typedef enum {
    ML_SCALE_MODE_TRAINING = 0,
    ML_SCALE_MODE_INFERENCE_FULL_CONTEXT = 1,
    ML_SCALE_MODE_INFERENCE_KV_CACHE = 2
} ml_scale_mode;

typedef struct {
    ml_transformer_config config;
    int batch_size;
    int sequence_length;
    ml_scale_precision storage_precision;
    ml_scale_mode mode;
    ml_cli_optimizer optimizer;
    size_t dataset_bytes;
    size_t manifest_record_count;
} ml_scale_accounting_request;

typedef struct {
    size_t parameter_count;
    size_t parameter_bytes;
    size_t gradient_bytes;
    size_t optimizer_state_bytes;
    size_t activation_workspace_bytes;
    size_t attention_bytes;
    size_t kv_cache_bytes;
    size_t dataset_bytes;
    size_t manifest_bytes;
    size_t manifest_staging_bytes;
    size_t checkpoint_staging_bytes;
    size_t checkpoint_file_bytes;
    size_t total_persistent_bytes;
    size_t total_peak_estimated_bytes;
} ml_scale_memory_accounting;

/*
 * Compute owned payload bytes for one transformer execution envelope.
 *
 * FP32 is exact for current parameter, gradient, optimizer, workspace, KV,
 * dataset, manifest, and checkpoint payload allocations. FP16/BF16 are
 * architecture estimates only: parameter/activation/attention/KV storage uses
 * two bytes while gradients, Adam moments, dlogits, and the current TEZT v5
 * checkpoint remain FP32. Allocator overhead, executable code, stacks, and
 * fixed-size C metadata structs are intentionally excluded.
 *
 * Training includes the reusable workspace, dlogits, token/target batches,
 * gradients, and selected optimizer. Full-context inference includes its
 * reusable workspace. KV inference includes the actual cache allocation and
 * its incremental scratch, but not the mutually exclusive full-context
 * workspace. Manifest bytes are the decoded record array; manifest staging is
 * one canonical TEZM container. Checkpoint staging is the save-time payload
 * allocation and checkpoint_file_bytes includes its 20-byte envelope.
 *
 * All dimensions must be positive, sequence_length must not exceed
 * max_seq_len, d_model must be divisible by n_heads, and every arithmetic
 * operation is checked. The output is written only on success.
 */
ml_status ml_scale_memory_account(const ml_scale_accounting_request* request,
                                  ml_scale_memory_accounting* output);

#endif
