#ifndef ML_SHA256_H
#define ML_SHA256_H

#include <stddef.h>
#include <stdint.h>

#include "ml_status.h"

#define ML_SHA256_DIGEST_SIZE 32u
#define ML_SHA256_BLOCK_SIZE 64u

typedef struct {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t block[ML_SHA256_BLOCK_SIZE];
    size_t block_size;
    uint32_t initialized;
} ml_sha256_context;

/* Initialize a value-only streaming context. NULL is invalid. */
ml_status ml_sha256_init(ml_sha256_context* context);

/*
 * Append bytes without allocation. data may be NULL only when size is zero and
 * must not overlap context storage. SHA-256's 64-bit bit-length limit is
 * enforced before mutation. Every failure leaves context unchanged.
 */
ml_status ml_sha256_update(ml_sha256_context* context,
                           const uint8_t* data,
                           size_t size);

/*
 * Produce the digest without changing context. output must provide exactly the
 * 32-byte digest range and must not overlap context. Failure preserves output.
 */
ml_status ml_sha256_final(const ml_sha256_context* context,
                          uint8_t output[ML_SHA256_DIGEST_SIZE]);

/*
 * One-shot digest. Input and output may overlap because all input is consumed
 * before output is written. Failure preserves output.
 */
ml_status ml_sha256_digest(const uint8_t* data,
                           size_t size,
                           uint8_t output[ML_SHA256_DIGEST_SIZE]);

/*
 * Stream a file in binary mode and return its digest and exact byte count.
 * path, output, and out_size storage must be pairwise disjoint. Open, read,
 * digest, and close must all succeed before either output is modified.
 */
ml_status ml_sha256_file(const char* path,
                         uint8_t output[ML_SHA256_DIGEST_SIZE],
                         uint64_t* out_size);

#endif
