#include "ml_timer.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

static int ml_timer_capture_now(long long* out_ticks, long long* out_ticks_per_second) {
    if (out_ticks == NULL || out_ticks_per_second == NULL) {
        return 0;
    }

#ifdef _WIN32
    {
        LARGE_INTEGER counter;
        LARGE_INTEGER frequency;

        if (!QueryPerformanceCounter(&counter)) {
            return 0;
        }

        if (!QueryPerformanceFrequency(&frequency)) {
            return 0;
        }

        *out_ticks = counter.QuadPart;
        *out_ticks_per_second = frequency.QuadPart;
        return 1;
    }
#else
    {
        struct timespec ts;

        if (timespec_get(&ts, TIME_UTC) != TIME_UTC) {
            return 0;
        }

        *out_ticks = ((long long)ts.tv_sec * 1000000000LL) + (long long)ts.tv_nsec;
        *out_ticks_per_second = 1000000000LL;
        return 1;
    }
#endif
}

void ml_timer_reset(ml_timer* timer) {
    if (timer == NULL) {
        return;
    }

    timer->start_ticks = 0;
    timer->end_ticks = 0;
    timer->ticks_per_second = 0;
    timer->has_started = 0;
    timer->has_stopped = 0;
}

int ml_timer_start(ml_timer* timer) {
    long long now_ticks;
    long long now_ticks_per_second;

    if (timer == NULL) {
        return 0;
    }

    if (!ml_timer_capture_now(&now_ticks, &now_ticks_per_second)) {
        ml_timer_reset(timer);
        return 0;
    }

    timer->start_ticks = now_ticks;
    timer->end_ticks = 0;
    timer->ticks_per_second = now_ticks_per_second;
    timer->has_started = 1;
    timer->has_stopped = 0;

    return 1;
}

int ml_timer_stop(ml_timer* timer) {
    long long now_ticks;
    long long now_ticks_per_second;

    if (timer == NULL) {
        return 0;
    }

    if (!timer->has_started) {
        return 0;
    }

    if (!ml_timer_capture_now(&now_ticks, &now_ticks_per_second)) {
        return 0;
    }

    if (now_ticks_per_second != timer->ticks_per_second) {
        return 0;
    }

    timer->end_ticks = now_ticks;
    timer->has_stopped = 1;

    return 1;
}

int ml_timer_elapsed_seconds(const ml_timer* timer, double* out_seconds) {
    long long effective_end_ticks;
    long long current_ticks;
    long long current_ticks_per_second;

    if (timer == NULL || out_seconds == NULL) {
        return 0;
    }

    if (!timer->has_started) {
        return 0;
    }

    if (timer->ticks_per_second <= 0) {
        return 0;
    }

    if (timer->has_stopped) {
        effective_end_ticks = timer->end_ticks;
    } else {
        if (!ml_timer_capture_now(&current_ticks, &current_ticks_per_second)) {
            return 0;
        }

        if (current_ticks_per_second != timer->ticks_per_second) {
            return 0;
        }

        effective_end_ticks = current_ticks;
    }

    if (effective_end_ticks < timer->start_ticks) {
        return 0;
    }

    *out_seconds = (double)(effective_end_ticks - timer->start_ticks) /
                   (double)timer->ticks_per_second;
    return 1;
}

int ml_timer_elapsed_milliseconds(const ml_timer* timer, double* out_milliseconds) {
    double elapsed_seconds;

    if (out_milliseconds == NULL) {
        return 0;
    }

    if (!ml_timer_elapsed_seconds(timer, &elapsed_seconds)) {
        return 0;
    }

    *out_milliseconds = elapsed_seconds * 1000.0;
    return 1;
}
