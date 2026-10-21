#ifndef ML_RNG_H
#define ML_RNG_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t state;
    uint32_t initial_seed;
    int is_seeded;
} ml_rng;

/*
 * A seeded RNG is valid only when is_seeded == 1 and both state and
 * initial_seed are nonzero. Public operations reject malformed state instead
 * of entering xorshift's absorbing all-zero sequence.
 */

/*
 * Reset RNG to deterministic empty state.
 */
void ml_rng_reset(ml_rng* rng);

/*
 * Seed the RNG explicitly.
 *
 * Rules:
 * - rng must be non-NULL
 * - seed value 0 is remapped internally to a fixed nonzero constant
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_rng_seed(ml_rng* rng, uint32_t seed);

/*
 * Return the currently remembered initial seed.
 *
 * Rules:
 * - rng must be non-NULL
 * - out_seed must be non-NULL
 * - rng must contain valid seeded state
 * - out_seed must not overlap rng storage
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_rng_get_initial_seed(const ml_rng* rng, uint32_t* out_seed);

/*
 * Generate the next 32-bit unsigned value.
 *
 * Rules:
 * - rng must be non-NULL
 * - out_value must be non-NULL
 * - rng must contain valid seeded state
 * - out_value must not overlap rng storage
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_rng_next_u32(ml_rng* rng, uint32_t* out_value);

/*
 * Generate the next unit-interval floating-point value in [0, 1).
 *
 * Rules:
 * - rng must be non-NULL
 * - out_value must be non-NULL
 * - rng must contain valid seeded state
 * - out_value must not overlap rng storage
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_rng_next_unit_f64(ml_rng* rng, double* out_value);

/*
 * Fill a buffer with deterministic RNG output.
 *
 * Rules:
 * - rng must be non-NULL
 * - out_values must be non-NULL when count > 0
 * - rng must be seeded
 * - count*sizeof(uint32_t) must fit in size_t
 * - the output byte range must not overlap rng storage
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_rng_fill_u32(ml_rng* rng, uint32_t* out_values, size_t count);

#endif
