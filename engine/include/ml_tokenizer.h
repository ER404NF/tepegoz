#ifndef ML_TOKENIZER_H
#define ML_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#include "ml_status.h"

#define ML_TOKENIZER_DESCRIPTOR_VERSION UINT32_C(1)
#define ML_TOKENIZER_KIND_EMPTY UINT32_C(0)
#define ML_TOKENIZER_KIND_BYTE UINT32_C(1)
#define ML_TOKENIZER_BYTE_VOCAB_SIZE UINT32_C(256)
#define ML_TOKENIZER_NO_TOKEN UINT32_MAX
#define ML_TOKENIZER_SERIALIZED_SIZE 40u

/*
 * Stable tokenizer identity used by datasets and intended for checkpoint
 * serialization.
 *
 * The byte tokenizer is a compatibility mode with token id == byte value for
 * all 256 possible bytes. It has no reserved BOS, EOS, padding, or unknown
 * token: every input byte is representable and arbitrary byte sequences are
 * reversible without UTF-8 validation. The descriptor owns no memory.
 */
typedef struct {
    uint32_t version;
    uint32_t kind;
    uint32_t vocab_size;
    uint32_t bos_token;
    uint32_t eos_token;
    uint32_t pad_token;
    uint32_t unk_token;
} ml_tokenizer;

/* Set the exact all-zero empty state. NULL is a no-op. */
void ml_tokenizer_set_empty(ml_tokenizer* tokenizer);

/* Return nonzero only for a canonical, supported tokenizer descriptor. */
int ml_tokenizer_is_valid(const ml_tokenizer* tokenizer);

/*
 * Construct the canonical byte tokenizer deterministically. tokenizer must be
 * non-NULL. Success replaces its complete value; NULL returns
 * ML_STATUS_INVALID_ARGUMENT and has no state to modify.
 */
ml_status ml_tokenizer_init_byte(ml_tokenizer* tokenizer);

/*
 * Encode bytes to stable uint32 token ids. For the byte tokenizer, every
 * output id equals its input byte. input may be NULL only when input_count is
 * zero; output may be NULL only when input_count is zero. output_capacity is
 * measured in token ids. tokenizer, input, output, and out_count storage must
 * be pairwise disjoint. On failure, output and out_count are unchanged.
 */
ml_status ml_tokenizer_encode(const ml_tokenizer* tokenizer,
                              const uint8_t* input,
                              size_t input_count,
                              uint32_t* output,
                              size_t output_capacity,
                              size_t* out_count);

/*
 * Decode stable uint32 token ids to bytes. Byte-token ids must be in 0..255.
 * input may be NULL only when input_count is zero; output may be NULL only
 * when input_count is zero. output_capacity is measured in bytes. All token
 * ids and storage ranges are validated before output or out_count mutation.
 */
ml_status ml_tokenizer_decode(const ml_tokenizer* tokenizer,
                              const uint32_t* input,
                              size_t input_count,
                              uint8_t* output,
                              size_t output_capacity,
                              size_t* out_count);

/*
 * Canonical TEZK v1 descriptor encoding: fixed-size little-endian fields and
 * CRC32C over all preceding bytes. Serializer outputs and out_count are
 * committed only on complete success. Deserialization requires exact length,
 * rejects corruption/unsupported descriptors, and preserves tokenizer on
 * failure. Source/destination ranges must be disjoint.
 */
ml_status ml_tokenizer_serialize(const ml_tokenizer* tokenizer,
                                 uint8_t* output,
                                 size_t output_capacity,
                                 size_t* out_count);
ml_status ml_tokenizer_deserialize(ml_tokenizer* tokenizer,
                                   const uint8_t* input,
                                   size_t input_count);

#endif
