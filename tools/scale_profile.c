#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

#include "ml_cli.h"
#include "ml_dataset_manifest.h"
#include "ml_dataset_pipeline.h"
#include "ml_scale_accounting.h"
#include "ml_timer.h"
#include "ml_tokenizer.h"
#include "ml_transformer_checkpoint.h"
#include "ml_transformer_infer.h"
#include "ml_transformer_train.h"
#include "top_dataset.h"
#include "top_tensor.h"

#ifndef TEPEGOZ_PROFILE_COMMIT
#define TEPEGOZ_PROFILE_COMMIT "unknown"
#endif

#ifndef TEPEGOZ_PROFILE_BUILD_TYPE
#define TEPEGOZ_PROFILE_BUILD_TYPE "unknown"
#endif

#define PROFILE_MAX_SAMPLES 11
#define PROFILE_IO_BYTES 65536u

typedef int (*profile_operation)(void* context);

typedef struct {
    const char* name;
    ml_transformer_config config;
    int batch;
    int sequence;
} profile_case;

typedef struct {
    profile_case definition;
    ml_transformer model;
    ml_transformer_gradients gradients;
    ml_transformer_adam_state adam;
    ml_transformer_workspace workspace;
    ml_transformer_kv_cache cache;
    uint8_t* tokens;
    mat_t dlogits;
    mat_t cache_logits;
    mat_t matmul_a;
    mat_t matmul_b;
    mat_t matmul_out;
    mat_t score_q;
    mat_t score_kt;
    mat_t score_base;
    mat_t score_work;
    mat_t norm_in;
    mat_t norm_out;
    f32* norm_gamma;
    f32* norm_beta;
    mat_t relu_source;
    mat_t relu_work;
    mat_t embedding_out;
    mat_t projection_out;
    mat_t accumulation;
    mat_t accumulation_source;
    ml_rng sample_rng;
} profile_model_state;

typedef struct {
    const char* dataset_path;
    const char* manifest_path;
    const char* checkpoint_path;
    ml_dataset_manifest_record records[3];
    ml_dataset_shard shards[3];
    size_t shard_count;
    ml_rng shard_rng;
    ml_transformer_train_context train;
    ml_cli_config train_config;
} profile_io_state;

static volatile double g_profile_sink = 0.0;

static int compare_double(const void* left, const void* right) {
    const double a = *(const double*)left;
    const double b = *(const double*)right;
    return (a > b) - (a < b);
}

static int profile_benchmark(const char* stage,
                             const char* case_name,
                             int warmups,
                             int repeats,
                             int iterations,
                             profile_operation operation,
                             void* context) {
    double samples[PROFILE_MAX_SAMPLES];
    int i;
    int j;

    if (stage == NULL || case_name == NULL || operation == NULL ||
        warmups < 0 || repeats <= 0 || repeats > PROFILE_MAX_SAMPLES ||
        iterations <= 0) return 0;
    for (i = 0; i < warmups; ++i) {
        for (j = 0; j < iterations; ++j) {
            if (!operation(context)) return 0;
        }
    }
    for (i = 0; i < repeats; ++i) {
        ml_timer timer;
        double milliseconds;
        ml_timer_reset(&timer);
        if (!ml_timer_start(&timer)) return 0;
        for (j = 0; j < iterations; ++j) {
            if (!operation(context)) return 0;
        }
        if (!ml_timer_stop(&timer) ||
            !ml_timer_elapsed_milliseconds(&timer, &milliseconds)) return 0;
        samples[i] = milliseconds / (double)iterations;
    }
    qsort(samples, (size_t)repeats, sizeof(samples[0]), compare_double);
    printf("%s,%s,%d,%d,%d,%.6f,%.6f,%.6f\n",
           stage, case_name, warmups, repeats, iterations,
           samples[repeats / 2], samples[(repeats - 1) / 10],
           samples[((repeats - 1) * 9) / 10]);
    return 1;
}

static void profile_fill_matrix(mat_t matrix, f32 scale) {
    size_t count = (size_t)matrix.rows * (size_t)matrix.cols;
    size_t i;
    for (i = 0u; i < count; ++i) {
        const int centered = (int)(i % 23u) - 11;
        matrix.data[i] = (f32)centered * scale;
    }
}

static int profile_matmul(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    if (mat_matmul(state->matmul_out, state->matmul_a,
                   state->matmul_b) != ML_STATUS_OK) return 0;
    g_profile_sink += state->matmul_out.data[0];
    return 1;
}

static int profile_attention_scores(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    if (mat_matmul(state->score_work, state->score_q,
                   state->score_kt) != ML_STATUS_OK) return 0;
    g_profile_sink += state->score_work.data[0];
    return 1;
}

static int profile_softmax_mask(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    int row;
    int col;
    if (mat_copy(state->score_work, state->score_base) != ML_STATUS_OK) return 0;
    for (row = 0; row < state->score_work.rows; ++row) {
        for (col = row + 1; col < state->score_work.cols; ++col) {
            state->score_work.data[(size_t)row * (size_t)state->score_work.cols +
                                   (size_t)col] = -INFINITY;
        }
    }
    if (mat_softmax_rowwise_inplace(state->score_work) != ML_STATUS_OK) return 0;
    g_profile_sink += state->score_work.data[0];
    return 1;
}

static int profile_normalization(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    if (mat_layernorm_rowwise(state->norm_out, state->norm_in,
                              state->norm_gamma, state->norm_beta,
                              1.0e-5f) != ML_STATUS_OK) return 0;
    g_profile_sink += state->norm_out.data[0];
    return 1;
}

static int profile_activation(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    if (mat_copy(state->relu_work, state->relu_source) != ML_STATUS_OK) return 0;
    mat_relu_inplace(state->relu_work);
    g_profile_sink += state->relu_work.data[0];
    return 1;
}

static int profile_embedding(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    const size_t count = (size_t)state->definition.batch *
                         (size_t)state->definition.sequence;
    if (mat_embedding_lookup(state->embedding_out, state->model.token_embedding,
                             state->tokens, count) != ML_STATUS_OK) return 0;
    g_profile_sink += state->embedding_out.data[0];
    return 1;
}

static int profile_projection(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    if (mat_matmul(state->projection_out, state->norm_in,
                   state->model.w_out) != ML_STATUS_OK) return 0;
    g_profile_sink += state->projection_out.data[0];
    return 1;
}

static int profile_forward(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    const size_t count = (size_t)state->definition.batch *
                         (size_t)state->definition.sequence;
    if (ml_transformer_forward(&state->model, state->tokens, count,
                               state->definition.batch,
                               state->definition.sequence,
                               state->workspace.logits,
                               &state->workspace) != ML_STATUS_OK) return 0;
    g_profile_sink += state->workspace.logits.data[0];
    return 1;
}

static int profile_backward(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    const size_t count = (size_t)state->definition.batch *
                         (size_t)state->definition.sequence;
    if (ml_transformer_backward(&state->model, state->tokens, count,
                                state->dlogits, &state->workspace,
                                &state->gradients) != ML_STATUS_OK) return 0;
    g_profile_sink += state->gradients.values.b_out[0];
    return 1;
}

static int profile_accumulation(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    if (mat_axpy_inplace(state->accumulation, 0.0001f,
                         state->accumulation_source) != ML_STATUS_OK) return 0;
    g_profile_sink += state->accumulation.data[0];
    return 1;
}

static int profile_sgd(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    if (ml_transformer_apply_sgd(&state->model, &state->gradients,
                                 1.0e-7f) != ML_STATUS_OK) return 0;
    g_profile_sink += state->model.b_out[0];
    return 1;
}

static int profile_adam(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    if (ml_transformer_apply_adam(&state->model, &state->gradients, &state->adam,
                                  1.0e-7f, 0.9f, 0.999f,
                                  1.0e-8f) != ML_STATUS_OK) return 0;
    g_profile_sink += state->model.b_out[0];
    return 1;
}

static int profile_autoregressive_kv(void* raw) {
    profile_model_state* state = (profile_model_state*)raw;
    uint8_t token = 7u;
    int position;
    if (ml_transformer_kv_cache_reset(&state->cache, &state->model) !=
            ML_STATUS_OK || !ml_rng_seed(&state->sample_rng, 123u)) return 0;
    for (position = 0; position < state->definition.sequence; ++position) {
        int sampled;
        if (ml_transformer_kv_cache_append(&state->cache, &state->model, token,
                                           state->cache_logits) != ML_STATUS_OK ||
            mat_topk_mask_inplace(state->cache_logits, 20) != ML_STATUS_OK ||
            mat_softmax_rowwise_inplace(state->cache_logits) != ML_STATUS_OK ||
            mat_sample_row_multinomial(state->cache_logits, 0,
                                       &state->sample_rng, &sampled) !=
                ML_STATUS_OK) return 0;
        token = (uint8_t)sampled;
    }
    g_profile_sink += token;
    return 1;
}

static void profile_model_state_free(profile_model_state* state) {
    if (state == NULL) return;
    ml_transformer_kv_cache_free(&state->cache);
    ml_transformer_adam_free(&state->adam);
    ml_transformer_gradients_free(&state->gradients);
    ml_transformer_workspace_free(&state->workspace);
    ml_transformer_free(&state->model);
    free(state->tokens);
    free(state->norm_gamma);
    free(state->norm_beta);
    mat_free(&state->dlogits);
    mat_free(&state->cache_logits);
    mat_free(&state->matmul_a);
    mat_free(&state->matmul_b);
    mat_free(&state->matmul_out);
    mat_free(&state->score_q);
    mat_free(&state->score_kt);
    mat_free(&state->score_base);
    mat_free(&state->score_work);
    mat_free(&state->norm_in);
    mat_free(&state->norm_out);
    mat_free(&state->relu_source);
    mat_free(&state->relu_work);
    mat_free(&state->embedding_out);
    mat_free(&state->projection_out);
    mat_free(&state->accumulation);
    mat_free(&state->accumulation_source);
    memset(state, 0, sizeof(*state));
}

static int profile_matrix_valid(mat_t matrix) {
    return matrix.data != NULL && matrix.rows > 0 && matrix.cols > 0;
}

static int profile_model_state_init(profile_model_state* state,
                                    const profile_case* definition,
                                    double* setup_milliseconds) {
    ml_timer timer;
    const size_t rows = (size_t)definition->batch * (size_t)definition->sequence;
    size_t parameter_count;
    size_t i;
    int head_dim;

    if (state == NULL || definition == NULL || setup_milliseconds == NULL ||
        rows > (size_t)INT_MAX ||
        ml_transformer_config_head_dim(&definition->config, &head_dim) !=
            ML_STATUS_OK ||
        ml_transformer_config_param_count(&definition->config,
                                          &parameter_count) != ML_STATUS_OK ||
        parameter_count > (size_t)INT_MAX) return 0;
    memset(state, 0, sizeof(*state));
    state->definition = *definition;
    ml_timer_reset(&timer);
    if (!ml_timer_start(&timer)) return 0;
    state->tokens = (uint8_t*)malloc(rows);
    state->norm_gamma = (f32*)malloc((size_t)definition->config.d_model * sizeof(f32));
    state->norm_beta = (f32*)calloc((size_t)definition->config.d_model, sizeof(f32));
    state->dlogits = mat_alloc((int)rows, ML_TRANSFORMER_VOCAB_SIZE);
    state->cache_logits = mat_alloc(1, ML_TRANSFORMER_VOCAB_SIZE);
    state->matmul_a = mat_alloc(definition->config.d_model,
                                definition->config.d_model);
    state->matmul_b = mat_alloc(definition->config.d_model,
                                definition->config.d_model);
    state->matmul_out = mat_alloc(definition->config.d_model,
                                  definition->config.d_model);
    state->score_q = mat_alloc(definition->sequence, head_dim);
    state->score_kt = mat_alloc(head_dim, definition->sequence);
    state->score_base = mat_alloc(definition->sequence, definition->sequence);
    state->score_work = mat_alloc(definition->sequence, definition->sequence);
    state->norm_in = mat_alloc((int)rows, definition->config.d_model);
    state->norm_out = mat_alloc((int)rows, definition->config.d_model);
    state->relu_source = mat_alloc((int)rows, definition->config.d_ff);
    state->relu_work = mat_alloc((int)rows, definition->config.d_ff);
    state->embedding_out = mat_alloc((int)rows, definition->config.d_model);
    state->projection_out = mat_alloc((int)rows, ML_TRANSFORMER_VOCAB_SIZE);
    state->accumulation = mat_alloc(1, (int)parameter_count);
    state->accumulation_source = mat_alloc(1, (int)parameter_count);
    if (state->tokens == NULL || state->norm_gamma == NULL ||
        state->norm_beta == NULL || !profile_matrix_valid(state->dlogits) ||
        !profile_matrix_valid(state->cache_logits) ||
        !profile_matrix_valid(state->matmul_a) ||
        !profile_matrix_valid(state->matmul_b) ||
        !profile_matrix_valid(state->matmul_out) ||
        !profile_matrix_valid(state->score_q) ||
        !profile_matrix_valid(state->score_kt) ||
        !profile_matrix_valid(state->score_base) ||
        !profile_matrix_valid(state->score_work) ||
        !profile_matrix_valid(state->norm_in) ||
        !profile_matrix_valid(state->norm_out) ||
        !profile_matrix_valid(state->relu_source) ||
        !profile_matrix_valid(state->relu_work) ||
        !profile_matrix_valid(state->embedding_out) ||
        !profile_matrix_valid(state->projection_out) ||
        !profile_matrix_valid(state->accumulation) ||
        !profile_matrix_valid(state->accumulation_source) ||
        ml_transformer_init(&state->model, &definition->config, 17u) !=
            ML_STATUS_OK ||
        ml_transformer_gradients_init(&state->gradients,
                                      &definition->config) != ML_STATUS_OK ||
        ml_transformer_adam_init(&state->adam, &definition->config) !=
            ML_STATUS_OK ||
        ml_transformer_workspace_init(&state->workspace, &definition->config,
                                      definition->batch,
                                      definition->sequence) != ML_STATUS_OK ||
        ml_transformer_kv_cache_init(&state->cache, &state->model) !=
            ML_STATUS_OK) {
        profile_model_state_free(state);
        return 0;
    }
    for (i = 0u; i < rows; ++i) state->tokens[i] = (uint8_t)(i % 251u);
    for (i = 0u; i < (size_t)definition->config.d_model; ++i) {
        state->norm_gamma[i] = 1.0f;
    }
    profile_fill_matrix(state->dlogits, 0.0001f);
    profile_fill_matrix(state->matmul_a, 0.001f);
    profile_fill_matrix(state->matmul_b, 0.001f);
    profile_fill_matrix(state->score_q, 0.01f);
    profile_fill_matrix(state->score_kt, 0.01f);
    profile_fill_matrix(state->score_base, 0.01f);
    profile_fill_matrix(state->norm_in, 0.01f);
    profile_fill_matrix(state->relu_source, 0.01f);
    profile_fill_matrix(state->accumulation_source, 0.00001f);
    mat_zero(state->accumulation);
    if (!profile_forward(state) || !profile_backward(state) ||
        !ml_timer_stop(&timer) ||
        !ml_timer_elapsed_milliseconds(&timer, setup_milliseconds)) {
        profile_model_state_free(state);
        return 0;
    }
    return 1;
}

static int profile_write_fixture(const char* path, size_t bytes, int variant) {
    FILE* file = fopen(path, "wb");
    size_t i;
    if (file == NULL) return 0;
    for (i = 0u; i < bytes; ++i) {
        const unsigned char value = (unsigned char)('a' + (int)((i + (size_t)variant) % 26u));
        if (fwrite(&value, 1u, 1u, file) != 1u) {
            (void)fclose(file);
            return 0;
        }
    }
    return fclose(file) == 0;
}

static int profile_dataset_load(void* raw) {
    profile_io_state* state = (profile_io_state*)raw;
    top_dataset dataset;
    top_dataset_set_empty(&dataset);
    if (top_dataset_load_bytes(&dataset, state->dataset_path) != ML_STATUS_OK) return 0;
    g_profile_sink += dataset.tokens[dataset.n / 2u];
    top_dataset_free(&dataset);
    return 1;
}

static int profile_manifest_verify(void* raw) {
    profile_io_state* state = (profile_io_state*)raw;
    ml_dataset_manifest_record* records = NULL;
    size_t count = 0u;
    if (ml_dataset_manifest_load_alloc(state->manifest_path, &records, &count) !=
        ML_STATUS_OK) return 0;
    g_profile_sink += (double)records[0].byte_size + (double)count;
    ml_dataset_manifest_records_free(records);
    return 1;
}

static int profile_shard_sample(void* raw) {
    profile_io_state* state = (profile_io_state*)raw;
    uint8_t context[32];
    uint8_t target = 0u;
    if (ml_dataset_sample_shards(state->records, 3u, state->shards,
                                 state->shard_count,
                                 TOP_DATASET_PARTITION_TRAIN,
                                 &state->shard_rng, sizeof(context), context,
                                 sizeof(context), &target) != ML_STATUS_OK) return 0;
    g_profile_sink += context[0] + target;
    return 1;
}

static int profile_checkpoint_save(void* raw) {
    profile_io_state* state = (profile_io_state*)raw;
    if (ml_transformer_checkpoint_save(&state->train, &state->train_config,
                                       state->checkpoint_path) != ML_STATUS_OK) return 0;
    g_profile_sink += (double)state->train.model.param_count;
    return 1;
}

static void profile_io_state_free(profile_io_state* state) {
    if (state == NULL) return;
    ml_transformer_train_context_free(&state->train);
    (void)remove(state->checkpoint_path);
    (void)remove(state->manifest_path);
    (void)remove("scale_profile_0_train.txt");
    (void)remove("scale_profile_1_validation.txt");
    (void)remove("scale_profile_2_test.txt");
    (void)remove(state->dataset_path);
    memset(state, 0, sizeof(*state));
}

static int profile_io_state_init(profile_io_state* state) {
    ml_tokenizer tokenizer;
    ml_dataset_reconciliation reconciliation;
    size_t shard_count = 0u;
    const char* sources[3] = {
        "scale_profile_0_train.txt",
        "scale_profile_1_validation.txt",
        "scale_profile_2_test.txt"
    };
    const ml_dataset_split splits[3] = {
        ML_DATASET_SPLIT_TRAIN,
        ML_DATASET_SPLIT_VALIDATION,
        ML_DATASET_SPLIT_TEST
    };
    int i;

    memset(state, 0, sizeof(*state));
    state->dataset_path = "scale_profile_dataset.txt";
    state->manifest_path = "scale_profile_manifest.tezm";
    state->checkpoint_path = "scale_profile_checkpoint.tezt";
    ml_transformer_train_context_set_empty(&state->train);
    if (!profile_write_fixture(state->dataset_path, PROFILE_IO_BYTES, 0) ||
        ml_tokenizer_init_byte(&tokenizer) != ML_STATUS_OK) goto fail;
    for (i = 0; i < 3; ++i) {
        ml_dataset_manifest_record_set_empty(&state->records[i]);
        if (!profile_write_fixture(sources[i], PROFILE_IO_BYTES / 8u, i + 1) ||
            ml_dataset_manifest_record_from_file(&state->records[i], sources[i],
                                                 "scale0-local-profile",
                                                 &tokenizer, 1u, splits[i]) !=
                ML_STATUS_OK) goto fail;
    }
    if (ml_dataset_manifest_save_file(state->manifest_path, state->records, 3u) !=
            ML_STATUS_OK ||
        ml_dataset_build_shard_plan(state->records, 3u, UINT64_C(123),
                                    state->shards, 3u, &shard_count,
                                    &reconciliation) != ML_STATUS_OK ||
        shard_count != 3u || !ml_rng_seed(&state->shard_rng, 777u)) goto fail;
    state->shard_count = shard_count;
    ml_cli_config_set_defaults(&state->train_config);
    state->train_config.mode = ML_CLI_MODE_TRAIN;
    state->train_config.arch = ML_CLI_ARCH_TRANSFORMER;
    state->train_config.data_path = state->dataset_path;
    state->train_config.ckpt_path = NULL;
    state->train_config.seed = 123u;
    state->train_config.batch = 1;
    state->train_config.n_layers = 2;
    state->train_config.n_heads = 2;
    state->train_config.d_model = 32;
    state->train_config.d_ff = 128;
    state->train_config.max_seq_len = 16;
    state->train_config.optimizer = ML_CLI_OPTIMIZER_ADAM;
    if (ml_transformer_train_setup(&state->train, &state->train_config) !=
        ML_STATUS_OK) goto fail;
    return 1;
fail:
    profile_io_state_free(state);
    return 0;
}

static size_t profile_peak_rss_bytes(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters;
    memset(&counters, 0, sizeof(counters));
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters,
                              (DWORD)sizeof(counters))) return 0u;
    return (size_t)counters.PeakWorkingSetSize;
#else
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) return 0u;
#if defined(__APPLE__)
    return (size_t)usage.ru_maxrss;
#else
    if ((size_t)usage.ru_maxrss > SIZE_MAX / 1024u) return 0u;
    return (size_t)usage.ru_maxrss * 1024u;
#endif
#endif
}

static const char* profile_compiler(void) {
#if defined(__clang__)
    return "clang-" __clang_version__;
#elif defined(__GNUC__)
    return "gcc-" __VERSION__;
#elif defined(_MSC_VER)
    return "msvc";
#else
    return "unknown";
#endif
}

static int profile_print_accounting(const profile_case* definition) {
    ml_scale_accounting_request request;
    ml_scale_memory_accounting result;
    size_t live_bytes;
    memset(&request, 0, sizeof(request));
    request.config = definition->config;
    request.batch_size = definition->batch;
    request.sequence_length = definition->sequence;
    request.storage_precision = ML_SCALE_PRECISION_FP32;
    request.mode = ML_SCALE_MODE_TRAINING;
    request.optimizer = ML_CLI_OPTIMIZER_ADAM;
    if (ml_scale_memory_account(&request, &result) != ML_STATUS_OK ||
        result.total_peak_estimated_bytes < result.checkpoint_staging_bytes ||
        result.total_peak_estimated_bytes - result.checkpoint_staging_bytes <
            result.manifest_staging_bytes) return 0;
    live_bytes = result.total_peak_estimated_bytes -
                 result.checkpoint_staging_bytes -
                 result.manifest_staging_bytes;
    printf("# accounted_live_training_bytes case=%s value=%zu\n",
           definition->name, live_bytes);
    printf("# accounted_checkpoint_staging_bytes case=%s value=%zu\n",
           definition->name, result.checkpoint_staging_bytes);
    return 1;
}

int main(int argc, char** argv) {
    const profile_case cases[] = {
        { "dev-32x2-c16-b2", { 32, 128, 2, 16, 2 }, 2, 16 },
        { "small-64x4-c32-b2", { 64, 256, 4, 32, 4 }, 2, 32 },
        { "medium-128x6-c64-b1", { 128, 512, 6, 64, 8 }, 1, 64 }
    };
    const int quick = argc == 2 && strcmp(argv[1], "--quick") == 0;
    const int warmups = quick ? 1 : 2;
    const int repeats = quick ? 3 : 9;
    const size_t case_count = quick ? 1u : sizeof(cases) / sizeof(cases[0]);
    const char* cpu = getenv("PROCESSOR_IDENTIFIER");
    size_t index;
    int ok = 1;

    if (argc > 2 || (argc == 2 && !quick)) {
        fprintf(stderr, "usage: %s [--quick]\n", argv[0]);
        return 2;
    }
    printf("# commit=%s\n", TEPEGOZ_PROFILE_COMMIT);
    printf("# build_type=%s\n", TEPEGOZ_PROFILE_BUILD_TYPE);
    printf("# compiler=%s\n", profile_compiler());
    printf("# cpu=%s\n", cpu != NULL ? cpu : "unavailable");
    printf("# threads=1\n");
    printf("stage,case,warmups,repeats,iterations,median_ms,p10_ms,p90_ms\n");
    for (index = 0u; index < case_count && ok; ++index) {
        profile_model_state state;
        double setup_ms;
        if (!profile_print_accounting(&cases[index]) ||
            !profile_model_state_init(&state, &cases[index], &setup_ms)) {
            ok = 0;
            break;
        }
        printf("model_setup,%s,0,1,1,%.6f,%.6f,%.6f\n",
               cases[index].name, setup_ms, setup_ms, setup_ms);
        ok = profile_benchmark("matrix_multiplication", cases[index].name,
                               warmups, repeats, 2, profile_matmul, &state) &&
             profile_benchmark("attention_scores", cases[index].name,
                               warmups, repeats, 2, profile_attention_scores,
                               &state) &&
             profile_benchmark("softmax_causal_mask", cases[index].name,
                               warmups, repeats, 2, profile_softmax_mask,
                               &state) &&
             profile_benchmark("normalization", cases[index].name,
                               warmups, repeats, 2, profile_normalization,
                               &state) &&
             profile_benchmark("feedforward_activation", cases[index].name,
                               warmups, repeats, 2, profile_activation,
                               &state) &&
             profile_benchmark("embedding", cases[index].name,
                               warmups, repeats, 2, profile_embedding,
                               &state) &&
             profile_benchmark("output_projection", cases[index].name,
                               warmups, repeats, 1, profile_projection,
                               &state) &&
             profile_benchmark("forward", cases[index].name,
                               warmups, repeats, 1, profile_forward, &state) &&
             profile_benchmark("backward", cases[index].name,
                               warmups, repeats, 1, profile_backward, &state) &&
             profile_benchmark("gradient_accumulation", cases[index].name,
                               warmups, repeats, 2, profile_accumulation,
                               &state) &&
             profile_benchmark("sgd_update", cases[index].name,
                               warmups, repeats, 1, profile_sgd, &state) &&
             profile_benchmark("adam_update", cases[index].name,
                               warmups, repeats, 1, profile_adam, &state) &&
             profile_benchmark("autoregressive_sampling_kv", cases[index].name,
                               warmups, repeats, 1, profile_autoregressive_kv,
                               &state);
        profile_model_state_free(&state);
    }
    if (ok) {
        profile_io_state io;
        if (!profile_io_state_init(&io)) {
            ok = 0;
        } else {
            ok = profile_benchmark("dataset_loading", "io-64k", warmups,
                                   repeats, 1, profile_dataset_load, &io) &&
                 profile_benchmark("manifest_verification", "io-3x8k",
                                   warmups, repeats, 1,
                                   profile_manifest_verify, &io) &&
                 profile_benchmark("shard_sampling", "io-8k-source",
                                   warmups, repeats, 1, profile_shard_sample,
                                   &io) &&
                 profile_benchmark("checkpoint_serialize_publish", "dev-adam",
                                   warmups, repeats, 1,
                                   profile_checkpoint_save, &io);
            profile_io_state_free(&io);
        }
    }
    printf("# observed_peak_rss_bytes=%zu\n", profile_peak_rss_bytes());
    printf("# sink=%.9f\n", g_profile_sink);
    printf("SCALE0 PROFILE RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
