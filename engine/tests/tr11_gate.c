#include <stdio.h>
#include <stdlib.h>

#define TR11_GATE_COMMAND_MAX 4096u

static int run_executable(const char* executable, const char* argument) {
    char command[TR11_GATE_COMMAND_MAX];
    int length;
    if (executable == NULL) return 0;
    if (argument == NULL) {
        length = snprintf(command, sizeof(command), "\"%s\"", executable);
    } else {
#ifdef _WIN32
        /* cmd.exe removes one outer quote pair before parsing a quoted program
         * plus quoted argument. Preserve both inner path quotes explicitly. */
        length = snprintf(command, sizeof(command), "\"\"%s\" \"%s\"\"",
                          executable, argument);
#else
        length = snprintf(command, sizeof(command), "\"%s\" \"%s\"",
                          executable, argument);
#endif
    }
    if (length < 0 || (size_t)length >= sizeof(command)) return 0;
    return system(command) == 0;
}

static void print_result(const char* label, int passed) {
    printf("%s: %s\n", label, passed ? "PASS" : "FAIL");
}

int main(int argc, char** argv) {
    int baseline;
    int tokenizer;
    int decision;
    int hash;
    int manifest;
    int pipeline;
    int workflow;
    int passed;

    if (argc != 9) {
        fprintf(stderr, "TR11 gate requires eight executable paths.\n");
        return 1;
    }
    baseline = run_executable(argv[1], NULL);
    tokenizer = run_executable(argv[2], NULL);
    decision = run_executable(argv[3], NULL);
    hash = run_executable(argv[4], NULL);
    manifest = run_executable(argv[5], NULL);
    pipeline = run_executable(argv[6], NULL);
    workflow = run_executable(argv[7], argv[8]);
    passed = baseline && tokenizer && decision && hash && manifest && pipeline &&
             workflow;

    puts("----------------------------------------");
    puts("TR11 COMPLETION GATE");
    puts("----------------------------------------");
    print_result("Preserved TR0-TR10 regression baseline", baseline);
    print_result("Versioned tokenizer identity and exact byte roundtrip", tokenizer);
    print_result("Byte-versus-candidate decision evidence", decision);
    print_result("Streamed source hashing", hash);
    print_result("Canonical transactional manifest", manifest);
    print_result("Policy, contamination, reconciliation and sharding", pipeline);
    print_result("Manifest train/resume/test/infer workflows", workflow);
    puts("----------------------------------------");
    printf("TR11 FINAL RESULT: %s\n", passed ? "PASS" : "FAIL");
    puts("----------------------------------------");
    return passed ? 0 : 1;
}
