#include "ml_sha256_test.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ml_sha256.h"

static int sha256_hex_nibble(char c, uint8_t* value) {
    if (c >= '0' && c <= '9') *value = (uint8_t)(c - '0');
    else if (c >= 'a' && c <= 'f') *value = (uint8_t)(c - 'a' + 10);
    else return 0;
    return 1;
}

static int sha256_matches_hex(const uint8_t digest[ML_SHA256_DIGEST_SIZE],
                              const char* expected) {
    size_t i;
    if (digest == NULL || expected == NULL || strlen(expected) != 64u) return 0;
    for (i = 0u; i < ML_SHA256_DIGEST_SIZE; ++i) {
        uint8_t high;
        uint8_t low;
        if (!sha256_hex_nibble(expected[i * 2u], &high) ||
            !sha256_hex_nibble(expected[i * 2u + 1u], &low) ||
            digest[i] != (uint8_t)((high << 4u) | low)) return 0;
    }
    return 1;
}

static ml_status sha256_test_known_answers(void) {
    static const uint8_t abc[] = { 'a', 'b', 'c' };
    static const uint8_t long_message[] =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    if (ml_sha256_digest(NULL, 0u, digest) != ML_STATUS_OK ||
        !sha256_matches_hex(digest,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") ||
        ml_sha256_digest(abc, sizeof(abc), digest) != ML_STATUS_OK ||
        !sha256_matches_hex(digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") ||
        ml_sha256_digest(long_message, sizeof(long_message) - 1u, digest) != ML_STATUS_OK ||
        !sha256_matches_hex(digest,
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status sha256_test_streaming_and_nonmutating_final(void) {
    static const uint8_t message[] = "The quick brown fox jumps over the lazy dog";
    ml_sha256_context context;
    ml_sha256_context before_final;
    uint8_t streaming[ML_SHA256_DIGEST_SIZE];
    uint8_t repeated[ML_SHA256_DIGEST_SIZE];
    uint8_t one_shot[ML_SHA256_DIGEST_SIZE];
    if (ml_sha256_init(&context) != ML_STATUS_OK ||
        ml_sha256_update(&context, message, 1u) != ML_STATUS_OK ||
        ml_sha256_update(&context, message + 1u, 7u) != ML_STATUS_OK ||
        ml_sha256_update(&context, NULL, 0u) != ML_STATUS_OK ||
        ml_sha256_update(&context, message + 8u, sizeof(message) - 9u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    before_final = context;
    if (ml_sha256_final(&context, streaming) != ML_STATUS_OK ||
        ml_sha256_final(&context, repeated) != ML_STATUS_OK ||
        ml_sha256_digest(message, sizeof(message) - 1u, one_shot) != ML_STATUS_OK ||
        memcmp(&context, &before_final, sizeof(context)) != 0 ||
        memcmp(streaming, repeated, sizeof(streaming)) != 0 ||
        memcmp(streaming, one_shot, sizeof(streaming)) != 0 ||
        !sha256_matches_hex(streaming,
            "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592")) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status sha256_test_million_a(void) {
    uint8_t block[1000];
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    ml_sha256_context context;
    size_t i;
    memset(block, 'a', sizeof(block));
    if (ml_sha256_init(&context) != ML_STATUS_OK) return ML_STATUS_ERROR;
    for (i = 0u; i < 1000u; ++i) {
        if (ml_sha256_update(&context, block, sizeof(block)) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }
    }
    if (ml_sha256_final(&context, digest) != ML_STATUS_OK ||
        !sha256_matches_hex(digest,
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status sha256_test_rejects_invalid_without_mutation(void) {
    static const uint8_t abc[] = { 'a', 'b', 'c' };
    ml_sha256_context context;
    ml_sha256_context before;
    uint8_t output[ML_SHA256_DIGEST_SIZE];
    uint8_t before_output[ML_SHA256_DIGEST_SIZE];
    if (ml_sha256_init(&context) != ML_STATUS_OK ||
        ml_sha256_update(&context, abc, sizeof(abc)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    before = context;
    memset(output, 0xA5, sizeof(output));
    memcpy(before_output, output, sizeof(output));
    if (ml_sha256_update(&context, NULL, 1u) != ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&context, &before, sizeof(context)) != 0 ||
        ml_sha256_update(&context, (const uint8_t*)&context, 1u) !=
            ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&context, &before, sizeof(context)) != 0 ||
        ml_sha256_final(&context, (uint8_t*)&context) != ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&context, &before, sizeof(context)) != 0 ||
        ml_sha256_digest(NULL, 1u, output) != ML_STATUS_INVALID_ARGUMENT ||
        memcmp(output, before_output, sizeof(output)) != 0) {
        return ML_STATUS_ERROR;
    }
    context.total_bytes = UINT64_MAX / 8u;
    context.block_size = (size_t)(context.total_bytes % ML_SHA256_BLOCK_SIZE);
    before = context;
    if (ml_sha256_update(&context, abc, 1u) != ML_STATUS_INVALID_ARGUMENT ||
        memcmp(&context, &before, sizeof(context)) != 0) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status sha256_test_file_streaming(void) {
    const char* path = "ml_sha256_file_test.bin";
    const char* missing = "ml_sha256_missing_file.bin";
    static const uint8_t content[] = { 'a', 'b', 'c' };
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    uint8_t before[ML_SHA256_DIGEST_SIZE];
    uint64_t size = UINT64_C(0xA5A5A5A5);
    FILE* file = fopen(path, "wb");
    ml_status result = ML_STATUS_ERROR;
    (void)remove(missing);
    if (file == NULL) return ML_STATUS_ERROR;
    if (fwrite(content, 1u, sizeof(content), file) != sizeof(content)) {
        (void)fclose(file);
        (void)remove(path);
        return ML_STATUS_ERROR;
    }
    if (fclose(file) != 0) {
        (void)remove(path);
        return ML_STATUS_ERROR;
    }
    memset(digest, 0xA5, sizeof(digest));
    memcpy(before, digest, sizeof(before));
    if (ml_sha256_file(path, digest, &size) != ML_STATUS_OK || size != 3u ||
        !sha256_matches_hex(digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")) {
        goto done;
    }
    memset(digest, 0xA5, sizeof(digest));
    memcpy(before, digest, sizeof(before));
    size = UINT64_C(0xA5A5A5A5);
    if (ml_sha256_file(missing, digest, &size) != ML_STATUS_IO_ERROR ||
        memcmp(digest, before, sizeof(digest)) != 0 ||
        size != UINT64_C(0xA5A5A5A5) ||
        ml_sha256_file("", digest, &size) != ML_STATUS_INVALID_ARGUMENT) {
        goto done;
    }
    result = ML_STATUS_OK;
done:
    (void)remove(path);
    return result;
}

ml_status ml_run_sha256_tests(void) {
    if (sha256_test_known_answers() != ML_STATUS_OK ||
        sha256_test_streaming_and_nonmutating_final() != ML_STATUS_OK ||
        sha256_test_million_a() != ML_STATUS_OK ||
        sha256_test_rejects_invalid_without_mutation() != ML_STATUS_OK ||
        sha256_test_file_streaming() != ML_STATUS_OK) {
        printf("[FAIL] SHA-256 tests\n");
        return ML_STATUS_ERROR;
    }
    printf("[PASS] SHA-256 tests\n");
    return ML_STATUS_OK;
}
