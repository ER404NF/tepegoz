#ifndef ML_BUILD_INFO_H
#define ML_BUILD_INFO_H

// Returns the compilation date.
const char* ml_build_date(void);

// Returns the compilation time.
const char* ml_build_time(void);

// Returns a human-readable compiler name.
const char* ml_build_compiler(void);

#endif
