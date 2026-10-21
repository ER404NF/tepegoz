#ifndef ML_REQUIRE_H
#define ML_REQUIRE_H

// If condition is false, assign the given status code and jump to cleanup.
#define ML_REQUIRE_OR_CLEANUP(condition, status_code) \
    do {                                              \
        if (!(condition)) {                           \
            status = (status_code);                   \
            goto cleanup;                             \
        }                                             \
    } while (0)

// If condition is false, assign the given status code and jump to finish.
#define ML_REQUIRE_OR_FINISH(condition, status_code) \
    do {                                             \
        if (!(condition)) {                          \
            status = (status_code);                  \
            goto finish;                             \
        }                                            \
       } while (0)
#endif
