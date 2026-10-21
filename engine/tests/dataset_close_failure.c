#include <stdio.h>
#include "top_dataset.h"

/* Inject a close failure after a successful read, without changing production
 * code or relying on a particular filesystem to fail nondeterministically. */
static int failing_close(FILE* file) {
    (void)fclose(file);
    return EOF;
}
#define fclose failing_close
#include "../src/top_dataset.c"
#undef fclose

int main(void) {
    const char* path = "dataset_close_failure_fixture.bin";
    top_dataset ds;
    FILE* file = fopen(path, "wb");
    ml_status status;
    if (file == NULL) return 1;
    if (fputs("abc", file) < 0) { fclose(file); remove(path); return 1; }
    if (fclose(file) != 0) { remove(path); return 1; }
    status = top_dataset_load_bytes(&ds, path);
    remove(path);
    if (status != ML_STATUS_IO_ERROR || ds.tokens != NULL || ds.n != 0) {
        top_dataset_free(&ds);
        return 1;
    }
    puts("Dataset close failure: IO_ERROR, allocation released");
    return 0;
}
