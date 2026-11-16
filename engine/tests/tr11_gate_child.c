#include <signal.h>
#include <string.h>

int main(int argc, char** argv) {
    static const char expected[] = "workflow arg & $ space";
    if (argc == 1) return 0;
    if (argc != 2) return 2;
    if (strcmp(argv[1], expected) == 0) return 0;
    if (strcmp(argv[1], "fail") == 0) return 7;
    if (strcmp(argv[1], "abnormal") == 0) {
        if (raise(SIGTERM) != 0) return 8;
        return 9;
    }
    return 3;
}
