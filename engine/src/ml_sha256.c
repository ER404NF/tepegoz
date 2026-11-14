#include "ml_sha256.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

#define ML_SHA256_INITIALIZED UINT32_C(0x53483236)

_Static_assert(sizeof(size_t) <= sizeof(uint64_t),
               "SHA-256 requires size_t to fit in uint64_t");

static const uint32_t k_sha256[64] = {
    UINT32_C(0x428a2f98), UINT32_C(0x71374491), UINT32_C(0xb5c0fbcf), UINT32_C(0xe9b5dba5),
    UINT32_C(0x3956c25b), UINT32_C(0x59f111f1), UINT32_C(0x923f82a4), UINT32_C(0xab1c5ed5),
    UINT32_C(0xd807aa98), UINT32_C(0x12835b01), UINT32_C(0x243185be), UINT32_C(0x550c7dc3),
    UINT32_C(0x72be5d74), UINT32_C(0x80deb1fe), UINT32_C(0x9bdc06a7), UINT32_C(0xc19bf174),
    UINT32_C(0xe49b69c1), UINT32_C(0xefbe4786), UINT32_C(0x0fc19dc6), UINT32_C(0x240ca1cc),
    UINT32_C(0x2de92c6f), UINT32_C(0x4a7484aa), UINT32_C(0x5cb0a9dc), UINT32_C(0x76f988da),
    UINT32_C(0x983e5152), UINT32_C(0xa831c66d), UINT32_C(0xb00327c8), UINT32_C(0xbf597fc7),
    UINT32_C(0xc6e00bf3), UINT32_C(0xd5a79147), UINT32_C(0x06ca6351), UINT32_C(0x14292967),
    UINT32_C(0x27b70a85), UINT32_C(0x2e1b2138), UINT32_C(0x4d2c6dfc), UINT32_C(0x53380d13),
    UINT32_C(0x650a7354), UINT32_C(0x766a0abb), UINT32_C(0x81c2c92e), UINT32_C(0x92722c85),
    UINT32_C(0xa2bfe8a1), UINT32_C(0xa81a664b), UINT32_C(0xc24b8b70), UINT32_C(0xc76c51a3),
    UINT32_C(0xd192e819), UINT32_C(0xd6990624), UINT32_C(0xf40e3585), UINT32_C(0x106aa070),
    UINT32_C(0x19a4c116), UINT32_C(0x1e376c08), UINT32_C(0x2748774c), UINT32_C(0x34b0bcb5),
    UINT32_C(0x391c0cb3), UINT32_C(0x4ed8aa4a), UINT32_C(0x5b9cca4f), UINT32_C(0x682e6ff3),
    UINT32_C(0x748f82ee), UINT32_C(0x78a5636f), UINT32_C(0x84c87814), UINT32_C(0x8cc70208),
    UINT32_C(0x90befffa), UINT32_C(0xa4506ceb), UINT32_C(0xbef9a3f7), UINT32_C(0xc67178f2)
};

static uint32_t sha256_rotate_right(uint32_t value, unsigned int count) {
    return (value >> count) | (value << (32u - count));
}

static int sha256_ranges_overlap(const void* a, size_t a_size,
                                 const void* b, size_t b_size) {
    uintptr_t a_start;
    uintptr_t b_start;
    if (a == NULL || b == NULL || a_size == 0u || b_size == 0u) return 0;
    a_start = (uintptr_t)a;
    b_start = (uintptr_t)b;
    if (a_size > UINTPTR_MAX - a_start || b_size > UINTPTR_MAX - b_start) return 1;
    return a_start < b_start + b_size && b_start < a_start + a_size;
}

static uint32_t sha256_load_u32_be(const uint8_t* input) {
    return ((uint32_t)input[0] << 24u) | ((uint32_t)input[1] << 16u) |
           ((uint32_t)input[2] << 8u) | (uint32_t)input[3];
}

static void sha256_store_u32_be(uint8_t* output, uint32_t value) {
    output[0] = (uint8_t)(value >> 24u);
    output[1] = (uint8_t)(value >> 16u);
    output[2] = (uint8_t)(value >> 8u);
    output[3] = (uint8_t)value;
}

static void sha256_transform(ml_sha256_context* context,
                             const uint8_t block[ML_SHA256_BLOCK_SIZE]) {
    uint32_t words[64];
    uint32_t a;
    uint32_t b;
    uint32_t c;
    uint32_t d;
    uint32_t e;
    uint32_t f;
    uint32_t g;
    uint32_t h;
    size_t i;
    for (i = 0u; i < 16u; ++i) words[i] = sha256_load_u32_be(block + i * 4u);
    for (i = 16u; i < 64u; ++i) {
        const uint32_t s0 = sha256_rotate_right(words[i - 15u], 7u) ^
                            sha256_rotate_right(words[i - 15u], 18u) ^
                            (words[i - 15u] >> 3u);
        const uint32_t s1 = sha256_rotate_right(words[i - 2u], 17u) ^
                            sha256_rotate_right(words[i - 2u], 19u) ^
                            (words[i - 2u] >> 10u);
        words[i] = words[i - 16u] + s0 + words[i - 7u] + s1;
    }
    a = context->state[0]; b = context->state[1];
    c = context->state[2]; d = context->state[3];
    e = context->state[4]; f = context->state[5];
    g = context->state[6]; h = context->state[7];
    for (i = 0u; i < 64u; ++i) {
        const uint32_t sum1 = sha256_rotate_right(e, 6u) ^
                              sha256_rotate_right(e, 11u) ^
                              sha256_rotate_right(e, 25u);
        const uint32_t choice = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + sum1 + choice + k_sha256[i] + words[i];
        const uint32_t sum0 = sha256_rotate_right(a, 2u) ^
                              sha256_rotate_right(a, 13u) ^
                              sha256_rotate_right(a, 22u);
        const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = sum0 + majority;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    context->state[0] += a; context->state[1] += b;
    context->state[2] += c; context->state[3] += d;
    context->state[4] += e; context->state[5] += f;
    context->state[6] += g; context->state[7] += h;
}

static int sha256_context_is_valid(const ml_sha256_context* context) {
    return context != NULL && context->initialized == ML_SHA256_INITIALIZED &&
           context->total_bytes <= UINT64_MAX / 8u &&
           context->block_size < ML_SHA256_BLOCK_SIZE &&
           context->block_size == (size_t)(context->total_bytes % ML_SHA256_BLOCK_SIZE);
}

ml_status ml_sha256_init(ml_sha256_context* context) {
    if (context == NULL) return ML_STATUS_INVALID_ARGUMENT;
    memset(context, 0, sizeof(*context));
    context->state[0] = UINT32_C(0x6a09e667);
    context->state[1] = UINT32_C(0xbb67ae85);
    context->state[2] = UINT32_C(0x3c6ef372);
    context->state[3] = UINT32_C(0xa54ff53a);
    context->state[4] = UINT32_C(0x510e527f);
    context->state[5] = UINT32_C(0x9b05688c);
    context->state[6] = UINT32_C(0x1f83d9ab);
    context->state[7] = UINT32_C(0x5be0cd19);
    context->initialized = ML_SHA256_INITIALIZED;
    return ML_STATUS_OK;
}

ml_status ml_sha256_update(ml_sha256_context* context,
                           const uint8_t* data,
                           size_t size) {
    size_t consumed = 0u;
    if (!sha256_context_is_valid(context) || (data == NULL && size > 0u) ||
        sha256_ranges_overlap(context, sizeof(*context), data, size) ||
        (uint64_t)size > UINT64_MAX / 8u ||
        context->total_bytes > UINT64_MAX / 8u - (uint64_t)size) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    while (consumed < size) {
        size_t available = ML_SHA256_BLOCK_SIZE - context->block_size;
        size_t take = size - consumed < available ? size - consumed : available;
        memcpy(context->block + context->block_size, data + consumed, take);
        context->block_size += take;
        context->total_bytes += (uint64_t)take;
        consumed += take;
        if (context->block_size == ML_SHA256_BLOCK_SIZE) {
            sha256_transform(context, context->block);
            context->block_size = 0u;
        }
    }
    return ML_STATUS_OK;
}

ml_status ml_sha256_final(const ml_sha256_context* context,
                          uint8_t output[ML_SHA256_DIGEST_SIZE]) {
    ml_sha256_context final_context;
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    uint64_t bit_length;
    size_t i;
    if (!sha256_context_is_valid(context) || output == NULL ||
        sha256_ranges_overlap(context, sizeof(*context), output,
                              ML_SHA256_DIGEST_SIZE)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    final_context = *context;
    bit_length = final_context.total_bytes * 8u;
    final_context.block[final_context.block_size++] = UINT8_C(0x80);
    if (final_context.block_size > 56u) {
        memset(final_context.block + final_context.block_size, 0,
               ML_SHA256_BLOCK_SIZE - final_context.block_size);
        sha256_transform(&final_context, final_context.block);
        final_context.block_size = 0u;
    }
    memset(final_context.block + final_context.block_size, 0,
           56u - final_context.block_size);
    for (i = 0u; i < 8u; ++i) {
        final_context.block[63u - i] = (uint8_t)(bit_length >> (i * 8u));
    }
    sha256_transform(&final_context, final_context.block);
    for (i = 0u; i < 8u; ++i) {
        sha256_store_u32_be(digest + i * 4u, final_context.state[i]);
    }
    memcpy(output, digest, sizeof(digest));
    return ML_STATUS_OK;
}

ml_status ml_sha256_digest(const uint8_t* data,
                           size_t size,
                           uint8_t output[ML_SHA256_DIGEST_SIZE]) {
    ml_sha256_context context;
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    ml_status status;
    if ((data == NULL && size > 0u) || output == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = ml_sha256_init(&context);
    if (status == ML_STATUS_OK) status = ml_sha256_update(&context, data, size);
    if (status == ML_STATUS_OK) status = ml_sha256_final(&context, digest);
    if (status == ML_STATUS_OK) memcpy(output, digest, sizeof(digest));
    return status;
}

ml_status ml_sha256_file(const char* path,
                         uint8_t output[ML_SHA256_DIGEST_SIZE],
                         uint64_t* out_size) {
    FILE* file;
    ml_sha256_context context;
    uint8_t buffer[32768];
    uint8_t digest[ML_SHA256_DIGEST_SIZE];
    uint64_t total = 0u;
    ml_status status = ML_STATUS_OK;
    size_t path_size;
    if (path == NULL || output == NULL || out_size == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    path_size = strlen(path) + 1u;
    if (path_size == 1u ||
        sha256_ranges_overlap(path, path_size, output, ML_SHA256_DIGEST_SIZE) ||
        sha256_ranges_overlap(path, path_size, out_size, sizeof(*out_size)) ||
        sha256_ranges_overlap(output, ML_SHA256_DIGEST_SIZE,
                              out_size, sizeof(*out_size))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    file = fopen(path, "rb");
    if (file == NULL) return ML_STATUS_IO_ERROR;
    status = ml_sha256_init(&context);
    while (status == ML_STATUS_OK) {
        const size_t bytes_read = fread(buffer, 1u, sizeof(buffer), file);
        if (bytes_read > 0u) {
            if (total > UINT64_MAX - (uint64_t)bytes_read) {
                status = ML_STATUS_INVALID_ARGUMENT;
                break;
            }
            status = ml_sha256_update(&context, buffer, bytes_read);
            total += (uint64_t)bytes_read;
        }
        if (bytes_read < sizeof(buffer)) {
            if (ferror(file)) status = ML_STATUS_IO_ERROR;
            else if (!feof(file)) status = ML_STATUS_IO_ERROR;
            break;
        }
    }
    if (status == ML_STATUS_OK) status = ml_sha256_final(&context, digest);
    if (fclose(file) != 0 && status == ML_STATUS_OK) status = ML_STATUS_IO_ERROR;
    if (status == ML_STATUS_OK) {
        memcpy(output, digest, sizeof(digest));
        *out_size = total;
    }
    return status;
}
