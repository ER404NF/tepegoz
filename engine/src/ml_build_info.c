#include "ml_build_info.h"

const char* ml_build_date(void) {
    return __DATE__;
}

const char* ml_build_time(void) {
    return __TIME__;
}

const char* ml_build_compiler(void) {
#if defined(_MSC_VER)
    return "MSVC";
#elif defined(__clang__)
    return "Clang";
#elif defined(__GNUC__)
    return "GCC";
#else
    return "Unknown Compiler";
#endif
}
