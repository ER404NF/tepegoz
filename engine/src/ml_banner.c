#include <stdio.h>
#include "ml_banner.h"
#include "ml_config.h"
#include "ml_build_info.h"

void ml_banner_print_startup(void) {
    printf("========================================\n");
    printf("Engine:   %s\n", ml_config_engine_name());
    printf("Version:  %s\n", ml_config_engine_version());
    printf("Build:    %s %s\n", ml_build_date(), ml_build_time());
    printf("Compiler: %s\n", ml_build_compiler());
    printf("========================================\n");
}
