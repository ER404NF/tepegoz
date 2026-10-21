#include "ml_infer_test.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "ml_console.h"
#include "ml_infer.h"
#include "ml_train.h"

static ml_status write_test_file(const char* path, const unsigned char* data, size_t n) {
    FILE* file;

    if (path == NULL || (data == NULL && n > 0)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    file = fopen(path, "wb");
    if (file == NULL) {
        return ML_STATUS_IO_ERROR;
    }

    if (n > 0 && fwrite(data, 1u, n, file) != n) {
        fclose(file);
        return ML_STATUS_IO_ERROR;
    }

    fclose(file);
    return ML_STATUS_OK;
}

/*
 * Trains a tiny model on a strongly repeating "abcd" pattern and saves it
 * to ckpt_path. Shared setup for the infer tests below.
 */
static ml_status train_and_save_pattern_model(const char* data_path, const char* ckpt_path) {
    unsigned char data[1200];
    ml_cli_config cfg;
    ml_train_context tc;
    f32 final_loss;
    int i;

    for (i = 0; i < (int)sizeof(data); ++i) {
        data[i] = (unsigned char)("abcd"[i % 4]);
    }

    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    ml_cli_config_set_defaults(&cfg);
    cfg.mode = ML_CLI_MODE_TRAIN;
    cfg.data_path = data_path;
    cfg.ctx = 4;
    cfg.d_embed = 8;
    cfg.h_dim = 16;
    cfg.batch = 4;
    cfg.seed = 42ULL;
    cfg.lr = 0.2;
    cfg.steps = 300;
    cfg.eval_every = 1000000;

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc, &cfg, &final_loss) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&tc.model, ckpt_path) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);
    return ML_STATUS_OK;
}

static ml_status infer_test_generate_reflects_trained_pattern(void) {
    const char* data_path = "ml_infer_test_pattern_data.txt";
    const char* ckpt_path = "ml_infer_test_pattern_ckpt.bin";
    ml_cli_config cfg;
    uint8_t generated[8];
    size_t generated_count;
    const char* expected = "abcdabcd";
    int matches;
    int i;

    if (train_and_save_pattern_model(data_path, ckpt_path) != ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    ml_cli_config_set_defaults(&cfg);
    cfg.mode = ML_CLI_MODE_INFER;
    cfg.ckpt_path = ckpt_path;
    cfg.prompt = "abcd";
    cfg.steps = 8;
    cfg.temp = 0.5;
    cfg.topk = 1; /* effectively greedy: only the top logit ever survives */
    cfg.seed = 1ULL;

    if (ml_generate(&cfg, generated, sizeof(generated), &generated_count) != ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    if (generated_count != 8u) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    /* Not requiring a perfect match -- this is a small model trained
     * briefly -- but a working pipeline on such a simple, strongly
     * repeating pattern should get most of it right under greedy
     * (topk=1) decoding. A majority match is a meaningful, non-flaky bar. */
    matches = 0;
    for (i = 0; i < 8; ++i) {
        if (generated[i] == (uint8_t)expected[i]) {
            matches++;
        }
    }

    if (matches < 6) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    remove(data_path);
    remove(ckpt_path);
    return ML_STATUS_OK;
}

static ml_status infer_test_generate_deterministic_given_seed(void) {
    const char* data_path = "ml_infer_test_determinism_data.txt";
    const char* ckpt_path = "ml_infer_test_determinism_ckpt.bin";
    ml_cli_config cfg;
    uint8_t generated_a[10];
    uint8_t generated_b[10];
    size_t count_a;
    size_t count_b;
    int i;

    if (train_and_save_pattern_model(data_path, ckpt_path) != ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    ml_cli_config_set_defaults(&cfg);
    cfg.mode = ML_CLI_MODE_INFER;
    cfg.ckpt_path = ckpt_path;
    cfg.prompt = "abcd";
    cfg.steps = 10;
    cfg.temp = 1.5; /* higher temperature so real sampling variance is exercised */
    cfg.topk = 0;
    cfg.seed = 55ULL;

    if (ml_generate(&cfg, generated_a, sizeof(generated_a), &count_a) != ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    if (ml_generate(&cfg, generated_b, sizeof(generated_b), &count_b) != ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    if (count_a != count_b) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < (int)count_a; ++i) {
        if (generated_a[i] != generated_b[i]) {
            remove(data_path);
            remove(ckpt_path);
            return ML_STATUS_ERROR;
        }
    }

    remove(data_path);
    remove(ckpt_path);
    return ML_STATUS_OK;
}

static ml_status infer_test_generate_rejects_bad_args(void) {
    const char* data_path = "ml_infer_test_bad_args_data.txt";
    const char* ckpt_path = "ml_infer_test_bad_args_ckpt.bin";
    ml_cli_config cfg;
    uint8_t generated[8];
    size_t generated_count;

    if (train_and_save_pattern_model(data_path, ckpt_path) != ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    ml_cli_config_set_defaults(&cfg);
    cfg.mode = ML_CLI_MODE_INFER;
    cfg.ckpt_path = ckpt_path;
    cfg.prompt = "abcd";
    cfg.steps = 8;
    cfg.temp = 1.0;
    cfg.topk = 0;
    cfg.seed = 1ULL;

    {
        union {
            size_t count;
            uint8_t bytes[32];
        } storage;
        uint8_t snapshot[sizeof(storage)];
        ml_cli_config cfg_snapshot;
        memcpy(&cfg_snapshot, &cfg, sizeof(cfg));
        memset(&storage, 0x5a, sizeof(storage));
        memcpy(snapshot, &storage, sizeof(storage));
        generated_count = 999u;
        if (ml_generate(&cfg, storage.bytes + 1, 8u, &storage.count) != ML_STATUS_INVALID_ARGUMENT ||
            memcmp(snapshot, &storage, sizeof(storage)) != 0 ||
            ml_generate(&cfg, (uint8_t*)&cfg.steps, 8u, &generated_count) != ML_STATUS_INVALID_ARGUMENT ||
            memcmp(&cfg, &cfg_snapshot, sizeof(cfg)) != 0 || generated_count != 999u ||
            ml_generate(&cfg, generated, sizeof(generated), (size_t*)&cfg) != ML_STATUS_INVALID_ARGUMENT ||
            memcmp(&cfg, &cfg_snapshot, sizeof(cfg)) != 0) {
            remove(data_path);
            remove(ckpt_path);
            return ML_STATUS_ERROR;
        }
    }

    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.temp = INFINITY;
        if (ml_generate(&bad_cfg, generated, sizeof(generated), &generated_count) != ML_STATUS_INVALID_ARGUMENT) {
            remove(data_path);
            remove(ckpt_path);
            return ML_STATUS_ERROR;
        }

        bad_cfg.temp = NAN;
        if (ml_generate(&bad_cfg, generated, sizeof(generated), &generated_count) != ML_STATUS_INVALID_ARGUMENT) {
            remove(data_path);
            remove(ckpt_path);
            return ML_STATUS_ERROR;
        }

        bad_cfg = cfg;
        bad_cfg.topk = -1;
        if (ml_generate(&bad_cfg, generated, sizeof(generated), &generated_count) != ML_STATUS_INVALID_ARGUMENT) {
            remove(data_path);
            remove(ckpt_path);
            return ML_STATUS_ERROR;
        }
    }

    /* Prompt shorter than the checkpoint's ctx (4). */
    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.prompt = "ab";
        if (ml_generate(&bad_cfg, generated, sizeof(generated), &generated_count) == ML_STATUS_OK) {
            remove(data_path);
            remove(ckpt_path);
            return ML_STATUS_ERROR;
        }
    }

    /* Nonexistent checkpoint. */
    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.ckpt_path = "ml_infer_test_does_not_exist.bin";
        if (ml_generate(&bad_cfg, generated, sizeof(generated), &generated_count) == ML_STATUS_OK) {
            remove(data_path);
            remove(ckpt_path);
            return ML_STATUS_ERROR;
        }
    }

    /* Output buffer too small. */
    if (ml_generate(&cfg, generated, 4u, &generated_count) == ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    /* NULL args. */
    if (ml_generate(NULL, generated, sizeof(generated), &generated_count) == ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    if (ml_generate(&cfg, NULL, sizeof(generated), &generated_count) == ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    if (ml_generate(&cfg, generated, sizeof(generated), NULL) == ML_STATUS_OK) {
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    remove(data_path);
    remove(ckpt_path);
    return ML_STATUS_OK;
}

static ml_status infer_test_temperature_numeric_range(void) {
    const char* path = "ml_infer_test_temperature_range.bin";
    const double temperatures[] = {nextafter(0.0, 1.0), DBL_MIN, 1e-40, 1.0, DBL_MAX};
    ml_model model;
    ml_rng rng;
    ml_cli_config cfg;
    uint8_t reference[32];
    uint8_t generated[32];
    size_t count;
    size_t i;
    size_t j;
    ml_status status = ML_STATUS_ERROR;

    ml_model_set_empty(&model);
    ml_rng_seed(&rng, 42u);
    if (ml_model_init(&model, 1, 1, 1, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    mat_fill(model.w2, 0.0f); /* Output is determined entirely by b2. */
    ml_cli_config_set_defaults(&cfg);
    cfg.ckpt_path = path;
    cfg.prompt = "x";
    cfg.steps = (int)sizeof(generated);
    cfg.topk = 1;
    model.b2[42] = 1.0f;
    if (ml_model_save_checkpoint(&model, path) != ML_STATUS_OK) {
        goto cleanup;
    }
    /* A unique top-1 choice must survive every positive finite temperature,
     * even when its reciprocal cannot be represented as a float. */
    for (i = 0; i < sizeof(temperatures) / sizeof(temperatures[0]); ++i) {
        cfg.temp = temperatures[i];
        if (ml_generate(&cfg, generated, sizeof(generated), &count) != ML_STATUS_OK ||
            count != sizeof(generated)) {
            goto cleanup;
        }
        for (j = 0; j < count; ++j) {
            if (generated[j] != 42u) {
                goto cleanup;
            }
        }
    }
    /* With no top-k mask, sufficiently cold sampling also selects the
     * unique maximum; negative scaled logits may legitimately become -inf. */
    cfg.topk = 0;
    cfg.temp = DBL_MIN;
    if (ml_generate(&cfg, generated, sizeof(generated), &count) != ML_STATUS_OK ||
        count != sizeof(generated)) {
        goto cleanup;
    }
    for (j = 0; j < count; ++j) {
        if (generated[j] != 42u) {
            goto cleanup;
        }
    }

    /* Softmax is invariant to a common logit offset. Compare seeded
     * uniform sampling at zero versus FLT_MAX, with the same temperature. */
    model.b2[42] = 0.0f;
    cfg.temp = 0.5;
    if (ml_model_save_checkpoint(&model, path) != ML_STATUS_OK ||
        ml_generate(&cfg, reference, sizeof(reference), &count) != ML_STATUS_OK ||
        count != sizeof(reference)) {
        goto cleanup;
    }
    for (j = 0; j < ML_MODEL_VOCAB_SIZE; ++j) {
        model.b2[j] = FLT_MAX;
    }
    if (ml_model_save_checkpoint(&model, path) != ML_STATUS_OK ||
        ml_generate(&cfg, generated, sizeof(generated), &count) != ML_STATUS_OK ||
        count != sizeof(generated) || memcmp(reference, generated, count) != 0) {
        goto cleanup;
    }
    status = ML_STATUS_OK;

cleanup:
    ml_model_free(&model);
    remove(path);
    return status;
}

static ml_status infer_test_binary_prompt_and_bounds(void) {
    const char* path = "ml_infer_test_binary.bin";
    const uint8_t prompt[] = {0, 0};
    uint8_t output[2] = {91, 92};
    size_t count = 73;
    ml_cli_config cfg;
    ml_model model;
    ml_rng rng;
    ml_status status = ML_STATUS_ERROR;
    ml_model_set_empty(&model);
    ml_rng_seed(&rng, 42u);
    if (ml_model_init(&model, 2, 1, 1, &rng) != ML_STATUS_OK) return ML_STATUS_ERROR;
    mat_fill(model.embedding, 0.0f);
    mat_fill(model.w1, 1.0f);
    mat_fill(model.w2, 0.0f);
    model.embedding.data[0] = 1.0f;
    model.w2.data[42] = 2.0f;
    model.b2[43] = 1.0f;
    if (ml_model_save_checkpoint(&model, path) != ML_STATUS_OK) goto cleanup;
    ml_cli_config_set_defaults(&cfg);
    cfg.ckpt_path = path;
    cfg.steps = 1;
    cfg.topk = 1;
    /* Both zero bytes must reach the model: they produce token 42. */
    if (ml_generate_bytes(&cfg, prompt, sizeof(prompt), output, sizeof(output), &count) != ML_STATUS_OK ||
        count != 1 || output[0] != 42) goto cleanup;
    cfg.prompt = "xx";
    if (ml_generate(&cfg, output, sizeof(output), &count) != ML_STATUS_OK || output[0] != 43) goto cleanup;
    count = 73;
    output[0] = 91;
    cfg.topk = 257;
    if (ml_generate(&cfg, output, sizeof(output), &count) != ML_STATUS_INVALID_ARGUMENT ||
        count != 73 || output[0] != 91) goto cleanup;
    cfg.topk = 256;
    cfg.seed = 4294967297ULL;
    if (ml_generate(&cfg, output, sizeof(output), &count) != ML_STATUS_INVALID_ARGUMENT ||
        count != 73 || output[0] != 91) goto cleanup;
    cfg.seed = UINT32_MAX;
    if (ml_generate(&cfg, output, sizeof(output), &count) != ML_STATUS_OK) goto cleanup;
    status = ML_STATUS_OK;
cleanup:
    ml_model_free(&model);
    remove(path);
    return status;
}

ml_status ml_run_infer_tests(void) {
    ml_print_separator();
    printf("Running ml_infer tests...\n");
    ml_print_separator();
    if (infer_test_binary_prompt_and_bounds() != ML_STATUS_OK) {
        ml_print_test_summary("ml_infer binary prompt and bounds", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (infer_test_generate_reflects_trained_pattern() != ML_STATUS_OK) {
        ml_print_test_summary("ml_infer generate-reflects-trained-pattern", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (infer_test_generate_deterministic_given_seed() != ML_STATUS_OK) {
        ml_print_test_summary("ml_infer generate-deterministic-given-seed", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (infer_test_generate_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_infer generate-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (infer_test_temperature_numeric_range() != ML_STATUS_OK) {
        ml_print_test_summary("ml_infer temperature numeric range", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("ml_infer tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
