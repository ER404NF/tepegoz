#ifndef ML_TEST_PROCESS_H
#define ML_TEST_PROCESS_H

#include <stddef.h>

/* Run one executable directly, without a command shell. */
int ml_test_process_run(const char* executable,
                        const char* const* arguments,
                        size_t argument_count);

#endif
