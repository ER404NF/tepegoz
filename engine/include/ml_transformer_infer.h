#ifndef ML_TRANSFORMER_INFER_H
#define ML_TRANSFORMER_INFER_H

#include <stddef.h>
#include <stdint.h>

#include "ml_cli.h"
#include "ml_status.h"

typedef struct {
    size_t workspace_initializations;
    size_t workspace_reuses;
} ml_transformer_infer_stats;

ml_status ml_transformer_roll_context(uint8_t* context,
                                      size_t* context_length,
                                      size_t capacity,
                                      uint8_t token);

ml_status ml_transformer_generate_bytes(const ml_cli_config* config,
                                        const uint8_t* prompt,
                                        size_t prompt_length,
                                        uint8_t* output,
                                        size_t output_capacity,
                                        size_t* out_count);

/*
 * Diagnostic form used by allocation-count regressions. Output, out_count,
 * and stats are committed only after complete successful generation; all are
 * unchanged on failure. A fixed-length context reuses one workspace.
 */
ml_status ml_transformer_generate_bytes_with_stats(
    const ml_cli_config* config,
    const uint8_t* prompt,
    size_t prompt_length,
    uint8_t* output,
    size_t output_capacity,
    size_t* out_count,
    ml_transformer_infer_stats* stats);

ml_status ml_transformer_generate(const ml_cli_config* config,
                                  uint8_t* output,
                                  size_t output_capacity,
                                  size_t* out_count);

#endif
