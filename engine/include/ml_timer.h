#ifndef ML_TIMER_H
#define ML_TIMER_H

typedef struct {
    long long start_ticks;
    long long end_ticks;
    long long ticks_per_second;
    int has_started;
    int has_stopped;
} ml_timer;

/*
 * Reset the timer to a deterministic clean state.
 */
void ml_timer_reset(ml_timer* timer);

/*
 * Start the timer.
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_timer_start(ml_timer* timer);

/*
 * Stop the timer.
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_timer_stop(ml_timer* timer);

/*
 * Compute elapsed time in seconds.
 *
 * Rules:
 * - timer must be non-NULL
 * - out_seconds must be non-NULL
 * - timer must have been started
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_timer_elapsed_seconds(const ml_timer* timer, double* out_seconds);

/*
 * Compute elapsed time in milliseconds.
 *
 * Rules:
 * - timer must be non-NULL
 * - out_milliseconds must be non-NULL
 * - timer must have been started
 *
 * Returns 1 on success, 0 on failure.
 */
int ml_timer_elapsed_milliseconds(const ml_timer* timer, double* out_milliseconds);

#endif
