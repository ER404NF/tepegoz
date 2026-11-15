#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ml_status.h"
#include "ml_timer.h"
#include "ml_tokenizer.h"

#define TR11_PAIR_CANDIDATE_VERSION 1u
#define TR11_PAIR_TOKEN_BASE 256u
#define TR11_BENCHMARK_ITERATIONS 100000u

/* Evaluation-only fixed pair vocabulary. Byte fallback makes every possible
 * input reversible; this is evidence for a decision, not a supported codec. */
static const uint8_t tr11_pairs[][2] = {
    {'t','h'}, {'h','e'}, {'i','n'}, {'e','r'}, {'r','e'}, {'a','n'},
    {'o','n'}, {'a','t'}, {'e','n'}, {'n','d'}, {'t','i'}, {'e','s'},
    {'o','r'}, {'t','e'}, {'o','f'}, {'e','d'}, {'i','s'}, {'i','t'},
    {'a','l'}, {'a','r'}, {'s','t'}, {'t','o'}, {'n','t'}, {'n','g'},
    {'s','e'}, {'h','a'}, {'a','s'}, {'o','u'}, {'i','o'}, {'l','e'},
    {'v','e'}, {'c','o'}, {'m','e'}, {'d','e'}, {'h','i'}, {'r','i'},
    {'r','o'}, {'i','c'}, {'n','e'}, {'e','a'}, {'r','a'}, {'c','e'},
    {'l','i'}, {'c','h'}, {'l','l'}, {'b','e'}, {'m','a'}, {'s','i'}
};

static int tr11_pair_index(uint8_t first, uint8_t second, size_t* output) {
    size_t i;
    for (i = 0u; i < sizeof(tr11_pairs) / sizeof(tr11_pairs[0]); ++i) {
        if (tr11_pairs[i][0] == first && tr11_pairs[i][1] == second) {
            *output = i;
            return 1;
        }
    }
    return 0;
}

static int tr11_pair_encode(const uint8_t* input, size_t input_count,
                            uint32_t* output, size_t output_capacity,
                            size_t* output_count) {
    size_t in = 0u;
    size_t out = 0u;
    if ((input == NULL && input_count != 0u) || output == NULL ||
        output_count == NULL || output_capacity < input_count) return 0;
    while (in < input_count) {
        size_t pair_index;
        if (in + 1u < input_count &&
            tr11_pair_index(input[in], input[in + 1u], &pair_index)) {
            output[out++] = TR11_PAIR_TOKEN_BASE + (uint32_t)pair_index;
            in += 2u;
        } else {
            output[out++] = (uint32_t)input[in++];
        }
    }
    *output_count = out;
    return 1;
}

static int tr11_pair_decode(const uint32_t* input, size_t input_count,
                            uint8_t* output, size_t output_capacity,
                            size_t* output_count) {
    size_t required = 0u;
    size_t in;
    size_t out = 0u;
    if ((input == NULL && input_count != 0u) || output == NULL ||
        output_count == NULL) return 0;
    for (in = 0u; in < input_count; ++in) {
        if (input[in] < TR11_PAIR_TOKEN_BASE) {
            if (required == SIZE_MAX) return 0;
            required += 1u;
        } else {
            const uint32_t index = input[in] - TR11_PAIR_TOKEN_BASE;
            if (index >= (uint32_t)(sizeof(tr11_pairs) /
                                   sizeof(tr11_pairs[0])) ||
                required > SIZE_MAX - 2u) return 0;
            required += 2u;
        }
    }
    if (required > output_capacity) return 0;
    for (in = 0u; in < input_count; ++in) {
        if (input[in] < TR11_PAIR_TOKEN_BASE) {
            output[out++] = (uint8_t)input[in];
        } else {
            const size_t index = (size_t)(input[in] - TR11_PAIR_TOKEN_BASE);
            output[out++] = tr11_pairs[index][0];
            output[out++] = tr11_pairs[index][1];
        }
    }
    *output_count = out;
    return 1;
}

static int run_fixture(const char* name, const uint8_t* bytes, size_t byte_count,
                       double* byte_encode_mib, double* pair_encode_mib,
                       double* byte_decode_mib, double* pair_decode_mib) {
    ml_tokenizer tokenizer;
    uint32_t* byte_tokens = NULL;
    uint32_t* pair_tokens = NULL;
    uint8_t* decoded = NULL;
    size_t byte_token_count = 0u;
    size_t pair_token_count = 0u;
    size_t decoded_count = 0u;
    size_t i;
    volatile uint32_t checksum = 0u;
    ml_timer timer;
    double seconds;
    int ok = 0;
    const char* stage = "allocation and roundtrip";

    byte_tokens = (uint32_t*)malloc(byte_count * sizeof(*byte_tokens));
    pair_tokens = (uint32_t*)malloc(byte_count * sizeof(*pair_tokens));
    decoded = (uint8_t*)malloc(byte_count);
    if (byte_tokens == NULL || pair_tokens == NULL || decoded == NULL ||
        ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK ||
        ml_tokenizer_encode(&tokenizer, bytes, byte_count, byte_tokens,
                            byte_count, &byte_token_count) != ML_STATUS_OK ||
        !tr11_pair_encode(bytes, byte_count, pair_tokens, byte_count,
                          &pair_token_count) ||
        !tr11_pair_decode(pair_tokens, pair_token_count, decoded, byte_count,
                          &decoded_count) ||
        byte_token_count != byte_count || decoded_count != byte_count ||
        memcmp(decoded, bytes, byte_count) != 0) goto done;

    stage = "byte encode throughput";
    ml_timer_reset(&timer);
    if (!ml_timer_start(&timer)) goto done;
    for (i = 0u; i < TR11_BENCHMARK_ITERATIONS; ++i) {
        if (ml_tokenizer_encode(&tokenizer, bytes, byte_count, byte_tokens,
                                byte_count, &byte_token_count) != ML_STATUS_OK) {
            goto done;
        }
        checksum ^= byte_tokens[i % byte_token_count];
    }
    if (!ml_timer_stop(&timer) ||
        !ml_timer_elapsed_seconds(&timer, &seconds) || seconds <= 0.0) goto done;
    *byte_encode_mib = ((double)byte_count * TR11_BENCHMARK_ITERATIONS /
                        (1024.0 * 1024.0)) / seconds;

    stage = "pair encode throughput";
    ml_timer_reset(&timer);
    if (!ml_timer_start(&timer)) goto done;
    for (i = 0u; i < TR11_BENCHMARK_ITERATIONS; ++i) {
        if (!tr11_pair_encode(bytes, byte_count, pair_tokens, byte_count,
                              &pair_token_count)) goto done;
        checksum ^= pair_tokens[i % pair_token_count];
    }
    if (!ml_timer_stop(&timer) ||
        !ml_timer_elapsed_seconds(&timer, &seconds) || seconds <= 0.0) goto done;
    *pair_encode_mib = ((double)byte_count * TR11_BENCHMARK_ITERATIONS /
                        (1024.0 * 1024.0)) / seconds;

    stage = "byte decode throughput";
    ml_timer_reset(&timer);
    if (!ml_timer_start(&timer)) goto done;
    for (i = 0u; i < TR11_BENCHMARK_ITERATIONS; ++i) {
        if (ml_tokenizer_decode(&tokenizer, byte_tokens, byte_token_count,
                                decoded, byte_count, &decoded_count) !=
            ML_STATUS_OK) goto done;
        checksum ^= decoded[i % decoded_count];
    }
    if (!ml_timer_stop(&timer) ||
        !ml_timer_elapsed_seconds(&timer, &seconds) || seconds <= 0.0) goto done;
    *byte_decode_mib = ((double)byte_count * TR11_BENCHMARK_ITERATIONS /
                        (1024.0 * 1024.0)) / seconds;

    stage = "pair decode throughput";
    ml_timer_reset(&timer);
    if (!ml_timer_start(&timer)) goto done;
    for (i = 0u; i < TR11_BENCHMARK_ITERATIONS; ++i) {
        if (!tr11_pair_decode(pair_tokens, pair_token_count, decoded,
                              byte_count, &decoded_count)) goto done;
        checksum ^= decoded[i % decoded_count];
    }
    if (!ml_timer_stop(&timer) ||
        !ml_timer_elapsed_seconds(&timer, &seconds) || seconds <= 0.0) goto done;
    *pair_decode_mib = ((double)byte_count * TR11_BENCHMARK_ITERATIONS /
                        (1024.0 * 1024.0)) / seconds;

    printf("fixture=%s bytes=%zu byte_tokens=%zu pair_tokens=%zu "
           "bytes_per_pair_token=%.6f reduction=%.2f%% checksum=%u\n",
           name, byte_count, byte_token_count, pair_token_count,
           (double)byte_count / (double)pair_token_count,
           100.0 * (1.0 - (double)pair_token_count / (double)byte_count),
           (unsigned)checksum);
    printf("throughput=%s byte_encode=%.2fMiB/s pair_encode=%.2fMiB/s "
           "byte_decode=%.2fMiB/s pair_decode=%.2fMiB/s\n",
           name, *byte_encode_mib, *pair_encode_mib, *byte_decode_mib,
           *pair_decode_mib);
    ok = 1;

done:
    if (!ok) fprintf(stderr, "fixture=%s failed_stage=%s\n", name, stage);
    free(decoded);
    free(pair_tokens);
    free(byte_tokens);
    return ok;
}

int main(void) {
    static const uint8_t english[] =
        "The reference tokenizer keeps every byte reversible while the "
        "candidate combines common English character pairs in this sentence.";
    static const uint8_t multilingual[] = {
        'I','t','a','l','i','a','n','o',':',' ',0x63,0x69,0x74,0x74,0xC3,0xA0,
        '.',' ','R','u','s','s','i','a','n',':',' ',0xD0,0x9F,0xD1,0x80,0xD0,0xB8,
        0xD0,0xB2,0xD0,0xB5,0xD1,0x82,'.',' ','J','a','p','a','n','e','s','e',
        ':',' ',0xE3,0x81,0x93,0xE3,0x82,0x93,0xE3,0x81,0xAB,0xE3,0x81,0xA1,
        0xE3,0x81,0xAF,'.',' ','A','r','a','b','i','c',':',' ',0xD9,0x85,0xD8,
        0xB1,0xD8,0xAD,0xD8,0xA8,0xD8,0xA7,'.'
    };
    uint8_t arbitrary[256];
    double rates[4];
    size_t i;

    for (i = 0u; i < sizeof(arbitrary); ++i) arbitrary[i] = (uint8_t)i;
    printf("candidate=TEZC-pair-v%u vocabulary=%zu byte_fallback=yes\n",
           TR11_PAIR_CANDIDATE_VERSION,
           TR11_PAIR_TOKEN_BASE + sizeof(tr11_pairs) / sizeof(tr11_pairs[0]));
    if (!run_fixture("english", english, sizeof(english) - 1u,
                     &rates[0], &rates[1], &rates[2], &rates[3]) ||
        !run_fixture("multilingual", multilingual, sizeof(multilingual),
                     &rates[0], &rates[1], &rates[2], &rates[3]) ||
        !run_fixture("arbitrary-bytes", arbitrary, sizeof(arbitrary),
                     &rates[0], &rates[1], &rates[2], &rates[3])) {
        return 1;
    }
    puts("TR11 TOKENIZER DECISION EVIDENCE: PASS");
    return 0;
}
