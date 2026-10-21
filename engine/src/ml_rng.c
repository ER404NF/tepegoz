#include "ml_rng.h"

#define ML_RNG_ZERO_SEED_FALLBACK 2463534242u

static int ml_rng_memory_ranges_overlap(const void* a, size_t a_bytes,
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

static int ml_rng_is_valid(const ml_rng* rng) {
    return rng != NULL && rng->is_seeded == 1 &&
           rng->state != 0u && rng->initial_seed != 0u;
}

void ml_rng_reset(ml_rng* rng) {
    if (rng == NULL) {
        return;
    }

    rng->state = 0u;
    rng->initial_seed = 0u;
    rng->is_seeded = 0;
}

int ml_rng_seed(ml_rng* rng, uint32_t seed) {
    uint32_t effective_seed;

    if (rng == NULL) {
        return 0;
    }

    effective_seed = seed;
    if (effective_seed == 0u) {
        effective_seed = ML_RNG_ZERO_SEED_FALLBACK;
    }

    rng->state = effective_seed;
    rng->initial_seed = effective_seed;
    rng->is_seeded = 1;

    return 1;
}

int ml_rng_get_initial_seed(const ml_rng* rng, uint32_t* out_seed) {
    if (rng == NULL || out_seed == NULL) {
        return 0;
    }

    if (!ml_rng_is_valid(rng)) {
        return 0;
    }

    if (ml_rng_memory_ranges_overlap(rng, sizeof(*rng),
                                     out_seed, sizeof(*out_seed))) {
        return 0;
    }

    *out_seed = rng->initial_seed;
    return 1;
}

int ml_rng_next_u32(ml_rng* rng, uint32_t* out_value) {
    uint32_t x;

    if (rng == NULL || out_value == NULL) {
        return 0;
    }

    if (!ml_rng_is_valid(rng)) {
        return 0;
    }

    if (ml_rng_memory_ranges_overlap(rng, sizeof(*rng),
                                     out_value, sizeof(*out_value))) {
        return 0;
    }

    x = rng->state;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    rng->state = x;
    *out_value = x;

    return 1;
}

int ml_rng_next_unit_f64(ml_rng* rng, double* out_value) {
    uint32_t raw_value;

    if (rng == NULL || out_value == NULL) {
        return 0;
    }

    if (ml_rng_memory_ranges_overlap(rng, sizeof(*rng),
                                     out_value, sizeof(*out_value))) {
        return 0;
    }

    if (!ml_rng_next_u32(rng, &raw_value)) {
        return 0;
    }

    *out_value = (double)raw_value / 4294967296.0;
    return 1;
}

int ml_rng_fill_u32(ml_rng* rng, uint32_t* out_values, size_t count) {
    size_t i;

    if (rng == NULL) {
        return 0;
    }

    if (count > 0 && out_values == NULL) {
        return 0;
    }

    if (count > ((size_t)-1) / sizeof(*out_values)) {
        return 0;
    }

    if (!ml_rng_is_valid(rng)) {
        return 0;
    }

    if (ml_rng_memory_ranges_overlap(rng, sizeof(*rng),
                                     out_values, count * sizeof(*out_values))) {
        return 0;
    }

    for (i = 0; i < count; ++i) {
        if (!ml_rng_next_u32(rng, &out_values[i])) {
            return 0;
        }
    }

    return 1;
}
