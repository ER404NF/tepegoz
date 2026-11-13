#include "ml_tokenizer.h"

#include <stdint.h>
#include <string.h>

static int tokenizer_ranges_overlap(const void* a, size_t a_bytes,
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

static int tokenizer_storage_is_disjoint(const ml_tokenizer* tokenizer,
                                         const void* input,
                                         size_t input_bytes,
                                         const void* output,
                                         size_t output_bytes,
                                         const size_t* out_count) {
    const void* ranges[4] = {tokenizer, input, output, out_count};
    const size_t bytes[4] = {sizeof(*tokenizer), input_bytes, output_bytes,
                             sizeof(*out_count)};
    size_t i;
    size_t j;

    for (i = 0u; i < 4u; ++i) {
        for (j = i + 1u; j < 4u; ++j) {
            if (tokenizer_ranges_overlap(ranges[i], bytes[i],
                                         ranges[j], bytes[j])) {
                return 0;
            }
        }
    }
    return 1;
}

static void tokenizer_put_u32(uint8_t* output, uint32_t value) {
    output[0] = (uint8_t)value;
    output[1] = (uint8_t)(value >> 8u);
    output[2] = (uint8_t)(value >> 16u);
    output[3] = (uint8_t)(value >> 24u);
}

static uint32_t tokenizer_get_u32(const uint8_t* input) {
    return (uint32_t)input[0] |
           ((uint32_t)input[1] << 8u) |
           ((uint32_t)input[2] << 16u) |
           ((uint32_t)input[3] << 24u);
}

static uint32_t tokenizer_crc32c(const uint8_t* data, size_t count) {
    uint32_t crc = UINT32_MAX;
    size_t i;

    for (i = 0u; i < count; ++i) {
        unsigned int bit;
        crc ^= data[i];
        for (bit = 0u; bit < 8u; ++bit) {
            const uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1u) ^ (UINT32_C(0x82F63B78) & mask);
        }
    }
    return ~crc;
}

void ml_tokenizer_set_empty(ml_tokenizer* tokenizer) {
    if (tokenizer != NULL) {
        memset(tokenizer, 0, sizeof(*tokenizer));
    }
}

int ml_tokenizer_is_valid(const ml_tokenizer* tokenizer) {
    return tokenizer != NULL &&
           tokenizer->version == ML_TOKENIZER_DESCRIPTOR_VERSION &&
           tokenizer->kind == ML_TOKENIZER_KIND_BYTE &&
           tokenizer->vocab_size == ML_TOKENIZER_BYTE_VOCAB_SIZE &&
           tokenizer->bos_token == ML_TOKENIZER_NO_TOKEN &&
           tokenizer->eos_token == ML_TOKENIZER_NO_TOKEN &&
           tokenizer->pad_token == ML_TOKENIZER_NO_TOKEN &&
           tokenizer->unk_token == ML_TOKENIZER_NO_TOKEN;
}

ml_status ml_tokenizer_init_byte(ml_tokenizer* tokenizer) {
    ml_tokenizer replacement;

    if (tokenizer == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ml_tokenizer_set_empty(&replacement);
    replacement.version = ML_TOKENIZER_DESCRIPTOR_VERSION;
    replacement.kind = ML_TOKENIZER_KIND_BYTE;
    replacement.vocab_size = ML_TOKENIZER_BYTE_VOCAB_SIZE;
    replacement.bos_token = ML_TOKENIZER_NO_TOKEN;
    replacement.eos_token = ML_TOKENIZER_NO_TOKEN;
    replacement.pad_token = ML_TOKENIZER_NO_TOKEN;
    replacement.unk_token = ML_TOKENIZER_NO_TOKEN;
    *tokenizer = replacement;
    return ML_STATUS_OK;
}

ml_status ml_tokenizer_encode(const ml_tokenizer* tokenizer,
                              const uint8_t* input,
                              size_t input_count,
                              uint32_t* output,
                              size_t output_capacity,
                              size_t* out_count) {
    size_t output_bytes;
    size_t i;

    if (!ml_tokenizer_is_valid(tokenizer) || out_count == NULL ||
        (input_count > 0u && (input == NULL || output == NULL)) ||
        output_capacity < input_count ||
        input_count > SIZE_MAX / sizeof(*output)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    output_bytes = input_count * sizeof(*output);
    if (!tokenizer_storage_is_disjoint(tokenizer, input, input_count,
                                       output, output_bytes, out_count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (i = 0u; i < input_count; ++i) {
        output[i] = (uint32_t)input[i];
    }
    *out_count = input_count;
    return ML_STATUS_OK;
}

ml_status ml_tokenizer_decode(const ml_tokenizer* tokenizer,
                              const uint32_t* input,
                              size_t input_count,
                              uint8_t* output,
                              size_t output_capacity,
                              size_t* out_count) {
    size_t input_bytes;
    size_t i;

    if (!ml_tokenizer_is_valid(tokenizer) || out_count == NULL ||
        (input_count > 0u && (input == NULL || output == NULL)) ||
        output_capacity < input_count ||
        input_count > SIZE_MAX / sizeof(*input)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    input_bytes = input_count * sizeof(*input);
    if (!tokenizer_storage_is_disjoint(tokenizer, input, input_bytes,
                                       output, input_count, out_count)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    for (i = 0u; i < input_count; ++i) {
        if (input[i] >= ML_TOKENIZER_BYTE_VOCAB_SIZE) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
    }

    for (i = 0u; i < input_count; ++i) {
        output[i] = (uint8_t)input[i];
    }
    *out_count = input_count;
    return ML_STATUS_OK;
}

ml_status ml_tokenizer_serialize(const ml_tokenizer* tokenizer,
                                 uint8_t* output,
                                 size_t output_capacity,
                                 size_t* out_count) {
    uint8_t encoded[ML_TOKENIZER_SERIALIZED_SIZE];
    size_t offset = 0u;
    const uint32_t fields[] = {
        ML_TOKENIZER_DESCRIPTOR_VERSION,
        tokenizer != NULL ? tokenizer->version : 0u,
        tokenizer != NULL ? tokenizer->kind : 0u,
        tokenizer != NULL ? tokenizer->vocab_size : 0u,
        tokenizer != NULL ? tokenizer->bos_token : 0u,
        tokenizer != NULL ? tokenizer->eos_token : 0u,
        tokenizer != NULL ? tokenizer->pad_token : 0u,
        tokenizer != NULL ? tokenizer->unk_token : 0u
    };
    size_t i;

    if (!ml_tokenizer_is_valid(tokenizer) || output == NULL ||
        out_count == NULL || output_capacity < sizeof(encoded) ||
        tokenizer_ranges_overlap(tokenizer, sizeof(*tokenizer),
                                 output, sizeof(encoded)) ||
        tokenizer_ranges_overlap(tokenizer, sizeof(*tokenizer),
                                 out_count, sizeof(*out_count)) ||
        tokenizer_ranges_overlap(output, sizeof(encoded),
                                 out_count, sizeof(*out_count))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    encoded[offset++] = (uint8_t)'T';
    encoded[offset++] = (uint8_t)'E';
    encoded[offset++] = (uint8_t)'Z';
    encoded[offset++] = (uint8_t)'K';
    for (i = 0u; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        tokenizer_put_u32(encoded + offset, fields[i]);
        offset += 4u;
    }
    tokenizer_put_u32(encoded + offset, tokenizer_crc32c(encoded, offset));
    offset += 4u;

    memcpy(output, encoded, offset);
    *out_count = offset;
    return ML_STATUS_OK;
}

ml_status ml_tokenizer_deserialize(ml_tokenizer* tokenizer,
                                   const uint8_t* input,
                                   size_t input_count) {
    ml_tokenizer decoded;
    size_t offset = 4u;
    uint32_t format_version;
    uint32_t stored_crc;
    uint32_t actual_crc;

    if (tokenizer == NULL || input == NULL ||
        input_count != ML_TOKENIZER_SERIALIZED_SIZE ||
        tokenizer_ranges_overlap(tokenizer, sizeof(*tokenizer),
                                 input, input_count) ||
        input[0] != (uint8_t)'T' || input[1] != (uint8_t)'E' ||
        input[2] != (uint8_t)'Z' || input[3] != (uint8_t)'K') {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    format_version = tokenizer_get_u32(input + offset);
    offset += 4u;
    ml_tokenizer_set_empty(&decoded);
    decoded.version = tokenizer_get_u32(input + offset); offset += 4u;
    decoded.kind = tokenizer_get_u32(input + offset); offset += 4u;
    decoded.vocab_size = tokenizer_get_u32(input + offset); offset += 4u;
    decoded.bos_token = tokenizer_get_u32(input + offset); offset += 4u;
    decoded.eos_token = tokenizer_get_u32(input + offset); offset += 4u;
    decoded.pad_token = tokenizer_get_u32(input + offset); offset += 4u;
    decoded.unk_token = tokenizer_get_u32(input + offset); offset += 4u;
    stored_crc = tokenizer_get_u32(input + offset);
    actual_crc = tokenizer_crc32c(input, offset);

    if (format_version != ML_TOKENIZER_DESCRIPTOR_VERSION ||
        stored_crc != actual_crc || !ml_tokenizer_is_valid(&decoded)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    *tokenizer = decoded;
    return ML_STATUS_OK;
}
