#include "ml_tokenizer_test.h"

#include <string.h>

#include "ml_tokenizer.h"

static ml_status tokenizer_test_empty_and_null(void) {
    ml_tokenizer tokenizer;

    memset(&tokenizer, 0xA5, sizeof(tokenizer));
    ml_tokenizer_set_empty(&tokenizer);
    if (tokenizer.version != 0u || tokenizer.kind != ML_TOKENIZER_KIND_EMPTY ||
        tokenizer.vocab_size != 0u || tokenizer.bos_token != 0u ||
        tokenizer.eos_token != 0u || tokenizer.pad_token != 0u ||
        tokenizer.unk_token != 0u || ml_tokenizer_is_valid(&tokenizer) ||
        ml_tokenizer_is_valid(NULL) ||
        ml_tokenizer_init_byte(NULL) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }
    ml_tokenizer_set_empty(NULL);
    return ML_STATUS_OK;
}

static ml_status tokenizer_test_byte_descriptor_known_answer(void) {
    ml_tokenizer first;
    ml_tokenizer second;

    memset(&first, 0xA5, sizeof(first));
    memset(&second, 0x5A, sizeof(second));
    if (ml_tokenizer_init_byte(&first) != ML_STATUS_OK ||
        ml_tokenizer_init_byte(&second) != ML_STATUS_OK ||
        !ml_tokenizer_is_valid(&first) || !ml_tokenizer_is_valid(&second) ||
        memcmp(&first, &second, sizeof(first)) != 0 ||
        first.version != ML_TOKENIZER_DESCRIPTOR_VERSION ||
        first.kind != ML_TOKENIZER_KIND_BYTE ||
        first.vocab_size != ML_TOKENIZER_BYTE_VOCAB_SIZE ||
        first.bos_token != ML_TOKENIZER_NO_TOKEN ||
        first.eos_token != ML_TOKENIZER_NO_TOKEN ||
        first.pad_token != ML_TOKENIZER_NO_TOKEN ||
        first.unk_token != ML_TOKENIZER_NO_TOKEN) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status tokenizer_test_rejects_corrupt_descriptor(void) {
    ml_tokenizer valid;
    ml_tokenizer corrupt;

    if (ml_tokenizer_init_byte(&valid) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

#define REJECT_CORRUPTION(field_, value_) do { \
    corrupt = valid; \
    corrupt.field_ = (value_); \
    if (ml_tokenizer_is_valid(&corrupt)) return ML_STATUS_ERROR; \
} while (0)
    REJECT_CORRUPTION(version, 0u);
    REJECT_CORRUPTION(kind, ML_TOKENIZER_KIND_EMPTY);
    REJECT_CORRUPTION(vocab_size, ML_TOKENIZER_BYTE_VOCAB_SIZE - 1u);
    REJECT_CORRUPTION(bos_token, 0u);
    REJECT_CORRUPTION(eos_token, 1u);
    REJECT_CORRUPTION(pad_token, 2u);
    REJECT_CORRUPTION(unk_token, 3u);
#undef REJECT_CORRUPTION

    return ML_STATUS_OK;
}

static ml_status tokenizer_test_byte_roundtrip_all_values(void) {
    ml_tokenizer tokenizer;
    uint8_t bytes[256];
    uint8_t decoded[256];
    uint32_t tokens[256];
    size_t encoded_count = SIZE_MAX;
    size_t decoded_count = SIZE_MAX;
    size_t i;

    for (i = 0u; i < 256u; ++i) {
        bytes[i] = (uint8_t)i;
        decoded[i] = 0xA5u;
        tokens[i] = UINT32_MAX;
    }
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_tokenizer_encode(&tokenizer, bytes, 256u, tokens, 256u,
                            &encoded_count) != ML_STATUS_OK ||
        encoded_count != 256u ||
        ml_tokenizer_decode(&tokenizer, tokens, 256u, decoded, 256u,
                            &decoded_count) != ML_STATUS_OK ||
        decoded_count != 256u || memcmp(bytes, decoded, 256u) != 0) {
        return ML_STATUS_ERROR;
    }
    for (i = 0u; i < 256u; ++i) {
        if (tokens[i] != (uint32_t)i) return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status tokenizer_test_empty_and_failure_preservation(void) {
    ml_tokenizer tokenizer;
    uint8_t input[3] = {0xC0u, 0x80u, 0xFFu};
    uint8_t decoded[3] = {9u, 9u, 9u};
    uint32_t tokens[3] = {99u, 99u, 99u};
    size_t count = 77u;

    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_tokenizer_encode(&tokenizer, NULL, 0u, NULL, 0u, &count) !=
            ML_STATUS_OK || count != 0u ||
        ml_tokenizer_decode(&tokenizer, NULL, 0u, NULL, 0u, &count) !=
            ML_STATUS_OK || count != 0u) {
        return ML_STATUS_ERROR;
    }

    count = 77u;
    if (ml_tokenizer_encode(&tokenizer, input, 3u, tokens, 2u, &count) !=
            ML_STATUS_INVALID_ARGUMENT || count != 77u ||
        tokens[0] != 99u || tokens[1] != 99u || tokens[2] != 99u) {
        return ML_STATUS_ERROR;
    }
    tokens[0] = 1u;
    tokens[1] = 256u;
    tokens[2] = 2u;
    if (ml_tokenizer_decode(&tokenizer, tokens, 3u, decoded, 3u, &count) !=
            ML_STATUS_INVALID_ARGUMENT || count != 77u ||
        decoded[0] != 9u || decoded[1] != 9u || decoded[2] != 9u) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status tokenizer_test_rejects_aliasing(void) {
    ml_tokenizer tokenizer;
    union {
        uint32_t tokens[2];
        uint8_t bytes[sizeof(uint32_t) * 2u];
    } storage;
    uint8_t output[2] = {7u, 7u};
    size_t count = 55u;

    storage.bytes[0] = 1u;
    storage.bytes[1] = 2u;
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_tokenizer_encode(&tokenizer, storage.bytes, 2u, storage.tokens,
                            2u, &count) != ML_STATUS_INVALID_ARGUMENT ||
        count != 55u) {
        return ML_STATUS_ERROR;
    }
    storage.tokens[0] = 1u;
    storage.tokens[1] = 2u;
    if (ml_tokenizer_decode(&tokenizer, storage.tokens, 2u, storage.bytes,
                            sizeof(storage.bytes), &count) !=
            ML_STATUS_INVALID_ARGUMENT || count != 55u ||
        ml_tokenizer_encode(&tokenizer, output, 2u, storage.tokens, 2u,
                            (size_t*)&tokenizer) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status tokenizer_test_serialization_known_answer(void) {
    static const uint8_t expected[ML_TOKENIZER_SERIALIZED_SIZE] = {
        'T', 'E', 'Z', 'K',
        1u, 0u, 0u, 0u, 1u, 0u, 0u, 0u,
        1u, 0u, 0u, 0u, 0u, 1u, 0u, 0u,
        0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xFFu, 0xFFu, 0xFFu, 0xFFu,
        0xDAu, 0x81u, 0x9Cu, 0xDAu
    };
    ml_tokenizer tokenizer;
    ml_tokenizer loaded;
    uint8_t encoded[ML_TOKENIZER_SERIALIZED_SIZE];
    size_t count = 0u;

    memset(&loaded, 0xA5, sizeof(loaded));
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_tokenizer_serialize(&tokenizer, encoded, sizeof(encoded), &count) !=
            ML_STATUS_OK || count != sizeof(encoded) ||
        memcmp(encoded, expected, sizeof(encoded)) != 0 ||
        ml_tokenizer_deserialize(&loaded, encoded, sizeof(encoded)) !=
            ML_STATUS_OK || memcmp(&loaded, &tokenizer, sizeof(loaded)) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status tokenizer_test_deserialize_rejects_corruption(void) {
    ml_tokenizer tokenizer;
    ml_tokenizer before;
    uint8_t encoded[ML_TOKENIZER_SERIALIZED_SIZE + 1u];
    size_t count = 0u;

    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_tokenizer_serialize(&tokenizer, encoded,
                               ML_TOKENIZER_SERIALIZED_SIZE, &count) !=
            ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    before = tokenizer;
    encoded[12] ^= 1u;
    if (ml_tokenizer_deserialize(&tokenizer, encoded,
                                 ML_TOKENIZER_SERIALIZED_SIZE) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&tokenizer, &before, sizeof(before)) != 0) {
        return ML_STATUS_ERROR;
    }
    encoded[12] ^= 1u;
    encoded[ML_TOKENIZER_SERIALIZED_SIZE] = 0u;
    if (ml_tokenizer_deserialize(&tokenizer, encoded,
                                 sizeof(encoded)) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_tokenizer_deserialize(&tokenizer, encoded,
                                 ML_TOKENIZER_SERIALIZED_SIZE - 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&tokenizer, &before, sizeof(before)) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status tokenizer_test_serialization_failure_preservation(void) {
    ml_tokenizer tokenizer;
    uint8_t encoded[ML_TOKENIZER_SERIALIZED_SIZE];
    uint8_t before[ML_TOKENIZER_SERIALIZED_SIZE];
    size_t count = 91u;

    memset(encoded, 0xA5, sizeof(encoded));
    memcpy(before, encoded, sizeof(before));
    if (ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_tokenizer_serialize(&tokenizer, encoded, sizeof(encoded) - 1u,
                               &count) != ML_STATUS_INVALID_ARGUMENT ||
        count != 91u || memcmp(encoded, before, sizeof(encoded)) != 0 ||
        ml_tokenizer_serialize(&tokenizer, encoded, sizeof(encoded),
                               (size_t*)(void*)encoded) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(encoded, before, sizeof(encoded)) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

ml_status ml_run_tokenizer_tests(void) {
    if (tokenizer_test_empty_and_null() != ML_STATUS_OK ||
        tokenizer_test_byte_descriptor_known_answer() != ML_STATUS_OK ||
        tokenizer_test_rejects_corrupt_descriptor() != ML_STATUS_OK ||
        tokenizer_test_byte_roundtrip_all_values() != ML_STATUS_OK ||
        tokenizer_test_empty_and_failure_preservation() != ML_STATUS_OK ||
        tokenizer_test_rejects_aliasing() != ML_STATUS_OK ||
        tokenizer_test_serialization_known_answer() != ML_STATUS_OK ||
        tokenizer_test_deserialize_rejects_corruption() != ML_STATUS_OK ||
        tokenizer_test_serialization_failure_preservation() != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}
