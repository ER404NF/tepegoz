#ifndef ML_TRANSFORMER_TEST_H
#define ML_TRANSFORMER_TEST_H

#include "ml_status.h"

/*
 * TR3 transformer parameter-lifecycle suite. Returns ML_STATUS_OK only if every
 * check passes; the TR3 completion gate derives its result from this value.
 */
ml_status ml_run_transformer_lifecycle_tests(void);

#endif
