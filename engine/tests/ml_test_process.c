#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "ml_test_process.h"

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifdef _WIN32
static int process_command_line_size(const char* executable,
                                     const char* const* arguments,
                                     size_t argument_count,
                                     size_t* output_size) {
    size_t total = strlen(executable);
    size_t i;
    if (output_size == NULL) return 0;
    for (i = 0u; i < argument_count; ++i) {
        const size_t length = strlen(arguments[i]);
        if (total > SIZE_MAX - length) return 0;
        total += length;
    }
    if (argument_count == SIZE_MAX || argument_count + 1u > SIZE_MAX / 3u ||
        total > (SIZE_MAX - 3u * (argument_count + 1u) - 1u) / 2u) {
        return 0;
    }
    *output_size = total * 2u + 3u * (argument_count + 1u) + 1u;
    return 1;
}

static char* process_quote_argument(char* output, const char* input) {
    size_t backslashes = 0u;
    *output++ = '"';
    while (*input != '\0') {
        if (*input == '\\') {
            ++backslashes;
            ++input;
        } else if (*input == '"') {
            while (backslashes > 0u) {
                *output++ = '\\';
                *output++ = '\\';
                --backslashes;
            }
            *output++ = '\\';
            *output++ = *input++;
        } else {
            while (backslashes > 0u) {
                *output++ = '\\';
                --backslashes;
            }
            *output++ = *input++;
        }
    }
    while (backslashes > 0u) {
        *output++ = '\\';
        *output++ = '\\';
        --backslashes;
    }
    *output++ = '"';
    return output;
}
#endif

int ml_test_process_run(const char* executable,
                        const char* const* arguments,
                        size_t argument_count) {
    size_t i;
    if (executable == NULL ||
        (argument_count != 0u && arguments == NULL)) {
        return 0;
    }
    for (i = 0u; i < argument_count; ++i) {
        if (arguments[i] == NULL) return 0;
    }
#ifdef _WIN32
    {
        size_t command_line_size;
        char* command_line;
        char* output;
        STARTUPINFOA startup;
        PROCESS_INFORMATION process;
        DWORD exit_code = 1u;
        DWORD wait_result;
        BOOL created;
        if (!process_command_line_size(executable, arguments, argument_count,
                                       &command_line_size)) {
            return 0;
        }
        command_line = (char*)malloc(command_line_size);
        if (command_line == NULL) return 0;
        output = process_quote_argument(command_line, executable);
        for (i = 0u; i < argument_count; ++i) {
            *output++ = ' ';
            output = process_quote_argument(output, arguments[i]);
        }
        *output = '\0';
        memset(&startup, 0, sizeof(startup));
        memset(&process, 0, sizeof(process));
        startup.cb = sizeof(startup);
        created = CreateProcessA(executable, command_line, NULL, NULL, FALSE, 0u,
                                 NULL, NULL, &startup, &process);
        free(command_line);
        if (!created) return 0;
        wait_result = WaitForSingleObject(process.hProcess, INFINITE);
        if (wait_result == WAIT_OBJECT_0) {
            (void)GetExitCodeProcess(process.hProcess, &exit_code);
        }
        (void)CloseHandle(process.hThread);
        (void)CloseHandle(process.hProcess);
        return wait_result == WAIT_OBJECT_0 && exit_code == 0u;
    }
#else
    {
        char** child_argv;
        pid_t child;
        int status;
        pid_t waited;
        if (argument_count > (SIZE_MAX / sizeof(*child_argv)) - 2u) return 0;
        child_argv = (char**)malloc((argument_count + 2u) * sizeof(*child_argv));
        if (child_argv == NULL) return 0;
        child_argv[0] = (char*)executable;
        for (i = 0u; i < argument_count; ++i) {
            child_argv[i + 1u] = (char*)arguments[i];
        }
        child_argv[argument_count + 1u] = NULL;
        child = fork();
        if (child < 0) {
            free(child_argv);
            return 0;
        }
        if (child == 0) {
            execv(executable, child_argv);
            _exit(127);
        }
        free(child_argv);
        do {
            waited = waitpid(child, &status, 0);
        } while (waited < 0 && errno == EINTR);
        return waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
#endif
}
