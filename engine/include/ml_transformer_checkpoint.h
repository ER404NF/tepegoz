#ifndef ML_TRANSFORMER_CHECKPOINT_H
#define ML_TRANSFORMER_CHECKPOINT_H

#include "ml_cli.h"
#include "ml_status.h"
#include "ml_transformer_train.h"

#define ML_TRANSFORMER_CHECKPOINT_VERSION 5u
#define ML_TRANSFORMER_CHECKPOINT_TOKENIZER_VERSION 4u
#define ML_TRANSFORMER_CHECKPOINT_PRETOKENIZER_VERSION 3u
#define ML_TRANSFORMER_CHECKPOINT_LEGACY_VERSION 2u

/* Hard decode limits are checked before model or optimizer allocation. */
#define ML_TRANSFORMER_CHECKPOINT_MAX_FILE_BYTES (256u * 1024u * 1024u)
#define ML_TRANSFORMER_CHECKPOINT_MAX_PARAMETERS 20000000u
#define ML_TRANSFORMER_CHECKPOINT_MAX_D_MODEL 4096
#define ML_TRANSFORMER_CHECKPOINT_MAX_D_FF 16384
#define ML_TRANSFORMER_CHECKPOINT_MAX_LAYERS 256
#define ML_TRANSFORMER_CHECKPOINT_MAX_HEADS 4096
#define ML_TRANSFORMER_CHECKPOINT_MAX_SEQUENCE 65536

/*
 * TEZT v2-v5 is canonical little-endian. Its payload uses fixed-width integers
 * and IEEE-754 binary32/binary64 bit patterns and ends with a CRC32C over the
 * complete metadata/model/optimizer payload. v1 files are intentionally
 * rejected because they have native-layout fields and no integrity proof.
 * Version 2 carries no n_heads field and is migrated as exactly one attention
 * head. Versions 2 and 3 predate tokenizer metadata and migrate as the
 * canonical byte tokenizer. Version 3 records n_heads explicitly. Version 4
 * adds the canonical tokenizer descriptor. Version 5 adds exact split sizes
 * and optional dataset identity. New saves write v5; training migration from
 * v2-v4 is permitted only for the legacy two-way raw-dataset state.
 */

/* Deterministic, process-global I/O fault seam for the sequential test suite. */
typedef enum {
    ML_TRANSFORMER_CHECKPOINT_FAULT_NONE = 0,
    ML_TRANSFORMER_CHECKPOINT_FAULT_ALLOCATE,
    ML_TRANSFORMER_CHECKPOINT_FAULT_READ,
    ML_TRANSFORMER_CHECKPOINT_FAULT_WRITE,
    ML_TRANSFORMER_CHECKPOINT_FAULT_FLUSH,
    ML_TRANSFORMER_CHECKPOINT_FAULT_SYNC,
    ML_TRANSFORMER_CHECKPOINT_FAULT_CLOSE,
    ML_TRANSFORMER_CHECKPOINT_FAULT_REPLACE
} ml_transformer_checkpoint_fault;

/* occurrence is one-based. Always reset after a fault-injection test. */
void ml_transformer_checkpoint_test_set_fault(
    ml_transformer_checkpoint_fault fault,
    size_t occurrence);
void ml_transformer_checkpoint_test_reset_fault(void);

ml_status ml_transformer_checkpoint_save(
    const ml_transformer_train_context* context,
    const ml_cli_config* config,
    const char* path);

/* Transactional: failure leaves an already-valid context unchanged. */
ml_status ml_transformer_checkpoint_load(
    ml_transformer_train_context* context,
    const ml_cli_config* config,
    const char* path);

/*
 * Transactionally load only the validated model portion for inference. model
 * must be exact-empty or a valid owned model. Failure leaves it unchanged;
 * success frees a prior valid model and replaces it.
 */
ml_status ml_transformer_checkpoint_load_model(ml_transformer* model,
                                               const char* path);

#endif
