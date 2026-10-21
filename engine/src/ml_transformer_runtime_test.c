#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "ml_transformer_runtime_test.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "ml_console.h"
#include "ml_transformer.h"
#include "ml_transformer_checkpoint.h"
#include "ml_transformer_infer.h"
#include "ml_transformer_train.h"

#define TR3B_SENTINEL ((size_t)0xA55AA55Au)

static int runtime_mat_empty(mat_t m) {
    return m.data == NULL && m.rows == 0 && m.cols == 0;
}

static int runtime_workspace_empty(const ml_transformer_workspace* w) {
    return w != NULL && w->config.d_model == 0 && w->config.d_ff == 0 &&
           w->config.n_layers == 0 && w->config.max_seq_len == 0 &&
           w->batch_size == 0 && w->sequence_length == 0 &&
           w->element_count == 0u && w->allocator.calloc_fn == NULL &&
           w->allocator.free_fn == NULL && w->allocator.ctx == NULL &&
           w->layers == NULL && w->storage == NULL &&
           runtime_mat_empty(w->final_norm) && runtime_mat_empty(w->logits) &&
           runtime_mat_empty(w->scratch_hidden_a) &&
           runtime_mat_empty(w->scratch_hidden_b) &&
           runtime_mat_empty(w->scratch_hidden_c) && runtime_mat_empty(w->scratch_q) &&
           runtime_mat_empty(w->scratch_k) && runtime_mat_empty(w->scratch_v) &&
           runtime_mat_empty(w->scratch_ff_a) && runtime_mat_empty(w->scratch_ff_b) &&
           runtime_mat_empty(w->scratch_attention_a) &&
           runtime_mat_empty(w->scratch_attention_b);
}

static ml_status runtime_test_workspace_empty(void) {
    ml_transformer_workspace w;

    memset(&w, 0xA5, sizeof(w));
    ml_transformer_workspace_set_empty(&w);
    if (!runtime_workspace_empty(&w)) return ML_STATUS_ERROR;
    ml_transformer_workspace_set_empty(&w);
    if (!runtime_workspace_empty(&w)) return ML_STATUS_ERROR;
    ml_transformer_workspace_set_empty(NULL);
    return ML_STATUS_OK;
}

static ml_status runtime_test_workspace_sizes(void) {
    const ml_transformer_config cfg = { 2, 4, 2, 3 };
    ml_transformer_config bad = cfg;
    size_t count = TR3B_SENTINEL;
    size_t bytes = TR3B_SENTINEL;

    if (ml_transformer_workspace_element_count(&cfg, 2, 3, &count) != ML_STATUS_OK ||
        ml_transformer_workspace_byte_size(&cfg, 2, 3, &bytes) != ML_STATUS_OK ||
        count != 2100u || bytes != 8400u) {
        return ML_STATUS_ERROR;
    }
    count = TR3B_SENTINEL;
    bytes = TR3B_SENTINEL;
    bad.d_model = 0;
    if (ml_transformer_workspace_element_count(NULL, 2, 3, &count) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_workspace_element_count(&bad, 2, 3, &count) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_workspace_element_count(&cfg, 0, 3, &count) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_workspace_element_count(&cfg, 2, 0, &count) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_workspace_element_count(&cfg, 2, 4, &count) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_workspace_element_count(&cfg, 2, 3, NULL) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_workspace_byte_size(&cfg, 2, 3, NULL) !=
            ML_STATUS_INVALID_ARGUMENT ||
        count != TR3B_SENTINEL || bytes != TR3B_SENTINEL) {
        return ML_STATUS_ERROR;
    }
    bad.d_model = INT32_MAX;
    bad.d_ff = INT32_MAX;
    bad.n_layers = INT32_MAX;
    bad.max_seq_len = INT32_MAX;
    return ml_transformer_workspace_element_count(&bad, INT32_MAX, INT32_MAX,
                                                   &count) == ML_STATUS_INVALID_ARGUMENT &&
                   count == TR3B_SENTINEL
               ? ML_STATUS_OK
               : ML_STATUS_ERROR;
}

static int runtime_layer_shapes(const ml_transformer_layer_workspace* l,
                                int rows, int d, int f, int s) {
    return l->input.rows == rows && l->input.cols == d &&
           l->ln1.rows == rows && l->ln1.cols == d &&
           l->q.rows == rows && l->q.cols == d &&
           l->k.rows == rows && l->k.cols == d &&
           l->v.rows == rows && l->v.cols == d &&
           l->attention_probs.rows == rows && l->attention_probs.cols == s &&
           l->attention_output.rows == rows && l->attention_output.cols == d &&
           l->projected_attention.rows == rows && l->projected_attention.cols == d &&
           l->residual1.rows == rows && l->residual1.cols == d &&
           l->ln2.rows == rows && l->ln2.cols == d &&
           l->ff1_pre.rows == rows && l->ff1_pre.cols == f &&
           l->ff1.rows == rows && l->ff1.cols == f &&
           l->ff2.rows == rows && l->ff2.cols == d &&
           l->output.rows == rows && l->output.cols == d;
}

static ml_status runtime_test_workspace_init_reset_free(void) {
    const ml_transformer_config cfg = { 3, 5, 2, 4 };
    ml_transformer_workspace w;
    size_t i;

    ml_transformer_workspace_set_empty(&w);
    if (ml_transformer_workspace_init(&w, &cfg, 2, 4) != ML_STATUS_OK ||
        !ml_transformer_workspace_is_valid(&w) || w.element_count == 0u ||
        !runtime_layer_shapes(&w.layers[0], 8, 3, 5, 4) ||
        !runtime_layer_shapes(&w.layers[1], 8, 3, 5, 4) ||
        w.final_norm.rows != 8 || w.final_norm.cols != 3 ||
        w.logits.rows != 8 || w.logits.cols != ML_TRANSFORMER_VOCAB_SIZE) {
        ml_transformer_workspace_free(&w);
        return ML_STATUS_ERROR;
    }
    for (i = 0; i < w.element_count; ++i) w.storage[i] = (f32)(i + 1u);
    if (ml_transformer_workspace_reset(&w) != ML_STATUS_OK ||
        !ml_transformer_workspace_is_valid(&w)) {
        ml_transformer_workspace_free(&w);
        return ML_STATUS_ERROR;
    }
    for (i = 0; i < w.element_count; ++i) {
        if (w.storage[i] != 0.0f) {
            ml_transformer_workspace_free(&w);
            return ML_STATUS_ERROR;
        }
    }
    w.layers[0].q.cols++;
    if (ml_transformer_workspace_is_valid(&w) ||
        ml_transformer_workspace_reset(&w) != ML_STATUS_INVALID_ARGUMENT) {
        w.layers[0].q.cols--;
        ml_transformer_workspace_free(&w);
        return ML_STATUS_ERROR;
    }
    w.layers[0].q.cols--;
    ml_transformer_workspace_free(&w);
    if (!runtime_workspace_empty(&w)) return ML_STATUS_ERROR;
    ml_transformer_workspace_free(&w);
    ml_transformer_workspace_free(NULL);
    return runtime_workspace_empty(&w) ? ML_STATUS_OK : ML_STATUS_ERROR;
}

typedef struct {
    size_t calls;
    size_t fail_at;
    size_t live;
} runtime_allocator_tracker;

static void* runtime_test_calloc(void* ctx, size_t count, size_t size) {
    runtime_allocator_tracker* tracker = (runtime_allocator_tracker*)ctx;
    void* result;

    if (tracker->calls++ == tracker->fail_at) return NULL;
    result = calloc(count, size);
    if (result != NULL) tracker->live++;
    return result;
}

static void runtime_test_free(void* ctx, void* ptr) {
    runtime_allocator_tracker* tracker = (runtime_allocator_tracker*)ctx;

    if (ptr != NULL) {
        free(ptr);
        tracker->live--;
    }
}

static ml_status runtime_test_workspace_allocation_failures(void) {
    const ml_transformer_config cfg = { 4, 8, 2, 4 };
    size_t fail_at;

    for (fail_at = 0; fail_at < 2u; ++fail_at) {
        runtime_allocator_tracker tracker = { 0u, fail_at, 0u };
        ml_transformer_allocator allocator;
        ml_transformer_workspace w;

        allocator.calloc_fn = runtime_test_calloc;
        allocator.free_fn = runtime_test_free;
        allocator.ctx = &tracker;
        memset(&w, 0xCC, sizeof(w));
        if (ml_transformer_workspace_init_with_allocator(&w, &cfg, 2, 4,
                                                         &allocator) != ML_STATUS_ERROR ||
            !runtime_workspace_empty(&w) || tracker.live != 0u) {
            return ML_STATUS_ERROR;
        }
    }
    return ML_STATUS_OK;
}

typedef struct {
    const char* name;
    ml_status (*run)(void);
} runtime_test_case;

static ml_status runtime_run_cases(const char* group,
                                   const runtime_test_case* cases,
                                   size_t count) {
    ml_status overall = ML_STATUS_OK;
    size_t i;

    ml_print_separator();
    printf("Running ml_transformer %s tests...\n", group);
    ml_print_separator();
    for (i = 0; i < count; ++i) {
        char label[112];
        ml_status status = cases[i].run();
        (void)snprintf(label, sizeof(label), "ml_transformer %s", cases[i].name);
        ml_print_test_summary(label, status);
        if (status != ML_STATUS_OK) overall = ML_STATUS_ERROR;
    }
    return overall;
}

ml_status ml_run_transformer_workspace_tests(void) {
    static const runtime_test_case cases[] = {
        { "workspace-empty", runtime_test_workspace_empty },
        { "workspace-sizes", runtime_test_workspace_sizes },
        { "workspace-init-reset-free", runtime_test_workspace_init_reset_free },
        { "workspace-allocation-failures", runtime_test_workspace_allocation_failures },
    };
    return runtime_run_cases("workspace", cases, sizeof(cases) / sizeof(cases[0]));
}

static void runtime_zero_block(ml_transformer_block* block) {
    mat_zero(block->w_q);
    mat_zero(block->w_k);
    mat_zero(block->w_v);
    mat_zero(block->w_o);
    mat_zero(block->w_1);
    mat_zero(block->w_2);
    memset(block->b_1, 0, (size_t)block->w_1.cols * sizeof(f32));
    memset(block->b_2, 0, (size_t)block->w_2.cols * sizeof(f32));
}

static ml_status runtime_test_block_zero_sublayers_identity(void) {
    const ml_transformer_config cfg = { 3, 5, 1, 3 };
    ml_transformer model;
    ml_transformer_workspace workspace;
    mat_t input = mat_alloc(6, 3);
    mat_t output = mat_alloc(6, 3);
    size_t i;
    ml_status result = ML_STATUS_ERROR;

    ml_transformer_set_empty(&model);
    ml_transformer_workspace_set_empty(&workspace);
    if (input.data == NULL || output.data == NULL ||
        ml_transformer_init(&model, &cfg, 7u) != ML_STATUS_OK ||
        ml_transformer_workspace_init(&workspace, &cfg, 2, 3) != ML_STATUS_OK) {
        goto done;
    }
    runtime_zero_block(&model.blocks[0]);
    for (i = 0; i < 18u; ++i) input.data[i] = (f32)((int)i - 9) * 0.125f;
    if (ml_transformer_block_forward(&model, 0, input, output, &workspace) == ML_STATUS_OK &&
        memcmp(input.data, output.data, 18u * sizeof(f32)) == 0 &&
        ml_transformer_is_valid(&model)) {
        result = ML_STATUS_OK;
    }
done:
    mat_free(&input);
    mat_free(&output);
    ml_transformer_workspace_free(&workspace);
    ml_transformer_free(&model);
    return result;
}

static int runtime_rows_equal(const mat_t* a, const mat_t* b, int first, int count) {
    return memcmp(a->data + (size_t)first * (size_t)a->cols,
                  b->data + (size_t)first * (size_t)b->cols,
                  (size_t)count * (size_t)a->cols * sizeof(f32)) == 0;
}

static ml_status runtime_test_block_causal_and_batch_isolation(void) {
    const ml_transformer_config cfg = { 4, 7, 1, 3 };
    ml_transformer model;
    ml_transformer_workspace workspace;
    mat_t input_a = mat_alloc(6, 4);
    mat_t input_b = mat_alloc(6, 4);
    mat_t out_a = mat_alloc(6, 4);
    mat_t out_b = mat_alloc(6, 4);
    size_t i;
    ml_status result = ML_STATUS_ERROR;

    ml_transformer_set_empty(&model);
    ml_transformer_workspace_set_empty(&workspace);
    if (input_a.data == NULL || input_b.data == NULL || out_a.data == NULL || out_b.data == NULL ||
        ml_transformer_init(&model, &cfg, 19u) != ML_STATUS_OK ||
        ml_transformer_workspace_init(&workspace, &cfg, 2, 3) != ML_STATUS_OK) goto done;
    for (i = 0; i < 24u; ++i) input_a.data[i] = (f32)((int)(i % 9u) - 4) * 0.1f;
    memcpy(input_b.data, input_a.data, 24u * sizeof(f32));
    for (i = 8u; i < 12u; ++i) input_b.data[i] += 3.0f; /* batch 0 future row */
    for (i = 12u; i < 24u; ++i) input_b.data[i] -= 2.0f; /* all of batch 1 */
    if (ml_transformer_block_forward(&model, 0, input_a, out_a, &workspace) != ML_STATUS_OK ||
        ml_transformer_block_forward(&model, 0, input_b, out_b, &workspace) != ML_STATUS_OK ||
        !runtime_rows_equal(&out_a, &out_b, 0, 2)) goto done;

    /* Batch-one mutations cannot affect any batch-zero row; separate the two
     * properties with a third call that keeps batch zero identical. */
    memcpy(input_b.data, input_a.data, 24u * sizeof(f32));
    for (i = 12u; i < 24u; ++i) input_b.data[i] += 5.0f;
    if (ml_transformer_block_forward(&model, 0, input_b, out_b, &workspace) == ML_STATUS_OK &&
        runtime_rows_equal(&out_a, &out_b, 0, 3)) result = ML_STATUS_OK;
done:
    mat_free(&input_a); mat_free(&input_b); mat_free(&out_a); mat_free(&out_b);
    ml_transformer_workspace_free(&workspace);
    ml_transformer_free(&model);
    return result;
}

ml_status ml_run_transformer_block_forward_tests(void) {
    static const runtime_test_case cases[] = {
        { "block-zero-sublayers-identity", runtime_test_block_zero_sublayers_identity },
        { "block-causal-and-batch-isolation", runtime_test_block_causal_and_batch_isolation },
    };
    return runtime_run_cases("block forward", cases, sizeof(cases) / sizeof(cases[0]));
}

static ml_status runtime_test_model_forward_deterministic_and_causal(void) {
    const ml_transformer_config cfg = { 4, 7, 2, 3 };
    const uint8_t tokens_a[6] = { 4u, 4u, 4u, 9u, 8u, 7u };
    uint8_t tokens_b[6];
    ml_transformer model;
    ml_transformer_workspace workspace;
    mat_t logits_a = mat_alloc(6, ML_TRANSFORMER_VOCAB_SIZE);
    mat_t logits_b = mat_alloc(6, ML_TRANSFORMER_VOCAB_SIZE);
    ml_status result = ML_STATUS_ERROR;

    memcpy(tokens_b, tokens_a, sizeof(tokens_a));
    tokens_b[2] = 99u;
    ml_transformer_set_empty(&model);
    ml_transformer_workspace_set_empty(&workspace);
    if (logits_a.data == NULL || logits_b.data == NULL ||
        ml_transformer_init(&model, &cfg, 29u) != ML_STATUS_OK ||
        ml_transformer_workspace_init(&workspace, &cfg, 2, 3) != ML_STATUS_OK) goto done;
    if (ml_transformer_forward(&model, tokens_a, 6u, 2, 3, logits_a, &workspace) != ML_STATUS_OK ||
        ml_transformer_forward(&model, tokens_a, 6u, 2, 3, logits_b, &workspace) != ML_STATUS_OK ||
        memcmp(logits_a.data, logits_b.data, 6u * ML_TRANSFORMER_VOCAB_SIZE * sizeof(f32)) != 0 ||
        !all_finite_f32(logits_a.data, 6u * ML_TRANSFORMER_VOCAB_SIZE)) goto done;
    if (ml_transformer_forward(&model, tokens_b, 6u, 2, 3, logits_b, &workspace) == ML_STATUS_OK &&
        runtime_rows_equal(&logits_a, &logits_b, 0, 2) &&
        runtime_rows_equal(&logits_a, &logits_b, 3, 3)) result = ML_STATUS_OK;
done:
    mat_free(&logits_a); mat_free(&logits_b);
    ml_transformer_workspace_free(&workspace);
    ml_transformer_free(&model);
    return result;
}

static ml_status runtime_test_model_forward_rejects_invalid(void) {
    const ml_transformer_config cfg = { 2, 3, 1, 2 };
    const uint8_t tokens[2] = { 0u, 1u };
    ml_transformer model;
    ml_transformer_workspace workspace;
    mat_t logits = mat_alloc(2, ML_TRANSFORMER_VOCAB_SIZE);
    mat_t wrong = logits;
    ml_status result = ML_STATUS_ERROR;

    ml_transformer_set_empty(&model);
    ml_transformer_workspace_set_empty(&workspace);
    if (logits.data == NULL || ml_transformer_init(&model, &cfg, 3u) != ML_STATUS_OK ||
        ml_transformer_workspace_init(&workspace, &cfg, 1, 2) != ML_STATUS_OK) goto done;
    wrong.cols--;
    if (ml_transformer_forward(&model, NULL, 2u, 1, 2, logits, &workspace) ==
            ML_STATUS_INVALID_ARGUMENT &&
        ml_transformer_forward(&model, tokens, 1u, 1, 2, logits, &workspace) ==
            ML_STATUS_INVALID_ARGUMENT &&
        ml_transformer_forward(&model, tokens, 2u, 1, 2, wrong, &workspace) ==
            ML_STATUS_INVALID_ARGUMENT &&
        ml_transformer_block_forward(&model, -1, workspace.layers[0].input,
                                     workspace.layers[0].output, &workspace) ==
            ML_STATUS_INVALID_ARGUMENT) result = ML_STATUS_OK;
done:
    mat_free(&logits);
    ml_transformer_workspace_free(&workspace);
    ml_transformer_free(&model);
    return result;
}

ml_status ml_run_transformer_model_forward_tests(void) {
    static const runtime_test_case cases[] = {
        { "model-forward-deterministic-and-causal", runtime_test_model_forward_deterministic_and_causal },
        { "model-forward-rejects-invalid", runtime_test_model_forward_rejects_invalid },
    };
    return runtime_run_cases("model forward", cases, sizeof(cases) / sizeof(cases[0]));
}

static ml_status runtime_test_gradient_lifecycle(void) {
    const ml_transformer_config cfg = { 2, 3, 1, 2 };
    ml_transformer model;
    ml_transformer_gradients gradients;
    ml_status result = ML_STATUS_ERROR;

    ml_transformer_set_empty(&model);
    ml_transformer_gradients_set_empty(&gradients);
    if (ml_transformer_init(&model, &cfg, 5u) != ML_STATUS_OK ||
        ml_transformer_gradients_init(&gradients, &cfg) != ML_STATUS_OK ||
        !ml_transformer_gradients_is_valid(&gradients, &model)) goto done;
    gradients.values.w_out.data[0] = 9.0f;
    if (ml_transformer_gradients_zero(&gradients) == ML_STATUS_OK &&
        gradients.values.w_out.data[0] == 0.0f) result = ML_STATUS_OK;
done:
    ml_transformer_gradients_free(&gradients);
    ml_transformer_gradients_free(&gradients);
    ml_transformer_free(&model);
    return result;
}

static double runtime_objective(mat_t logits, mat_t upstream) {
    size_t i;
    double result = 0.0;
    for (i = 0; i < (size_t)logits.rows * (size_t)logits.cols; ++i) {
        result += (double)logits.data[i] * (double)upstream.data[i];
    }
    return result;
}

typedef struct {
    const char* name;
    f32* parameter;
    const f32* gradient;
} runtime_gradient_probe;

static int runtime_gradient_probe_matches(const runtime_gradient_probe* probe,
                                          ml_transformer* model,
                                          const uint8_t* tokens,
                                          ml_transformer_workspace* workspace,
                                          mat_t logits,
                                          mat_t upstream) {
    const f32 original = *probe->parameter;
    const f32 step = 1e-3f;
    double plus;
    double minus;
    double numeric;
    double analytic;
    double tolerance;

    *probe->parameter = original + step;
    if (ml_transformer_forward(model, tokens, 2u, 1, 2, logits, workspace) != ML_STATUS_OK) {
        *probe->parameter = original;
        return 0;
    }
    plus = runtime_objective(logits, upstream);
    *probe->parameter = original - step;
    if (ml_transformer_forward(model, tokens, 2u, 1, 2, logits, workspace) != ML_STATUS_OK) {
        *probe->parameter = original;
        return 0;
    }
    minus = runtime_objective(logits, upstream);
    *probe->parameter = original;
    numeric = (plus - minus) / (2.0 * (double)step);
    analytic = (double)*probe->gradient;
    tolerance = 0.015 + 0.04 * fmax(fabs(numeric), fabs(analytic));
    if (fabs(numeric - analytic) > tolerance) {
        printf("gradient mismatch %s: analytic=%.9g numeric=%.9g tolerance=%.9g\n",
               probe->name, analytic, numeric, tolerance);
        return 0;
    }
    return 1;
}

static ml_status runtime_test_backward_numerical_all_parameter_classes(void) {
    const ml_transformer_config cfg = { 2, 3, 1, 2 };
    const uint8_t tokens[2] = { 5u, 5u };
    ml_transformer model;
    ml_transformer_gradients gradients;
    ml_transformer_workspace workspace;
    mat_t logits = mat_alloc(2, ML_TRANSFORMER_VOCAB_SIZE);
    mat_t upstream = mat_alloc(2, ML_TRANSFORMER_VOCAB_SIZE);
    runtime_gradient_probe probes[19];
    size_t probe_count = 0u;
    size_t i;
    ml_status result = ML_STATUS_ERROR;

    ml_transformer_set_empty(&model);
    ml_transformer_gradients_set_empty(&gradients);
    ml_transformer_workspace_set_empty(&workspace);
    if (logits.data == NULL || upstream.data == NULL ||
        ml_transformer_init(&model, &cfg, 41u) != ML_STATUS_OK ||
        ml_transformer_gradients_init(&gradients, &cfg) != ML_STATUS_OK ||
        ml_transformer_workspace_init(&workspace, &cfg, 1, 2) != ML_STATUS_OK) goto done;
    for (i = 0; i < 2u * ML_TRANSFORMER_VOCAB_SIZE; ++i) {
        upstream.data[i] = (f32)((int)(i % 11u) - 5) * 0.001f;
    }
    if (ml_transformer_forward(&model, tokens, 2u, 1, 2, logits, &workspace) != ML_STATUS_OK ||
        ml_transformer_backward(&model, tokens, 2u, upstream, &workspace,
                                &gradients) != ML_STATUS_OK) goto done;

#define ADD_PROBE(label_, param_, grad_) do { \
    probes[probe_count].name = (label_); \
    probes[probe_count].parameter = (param_); \
    probes[probe_count].gradient = (grad_); \
    probe_count++; \
} while (0)
    ADD_PROBE("token_embedding", &model.token_embedding.data[10],
              &gradients.values.token_embedding.data[10]);
    ADD_PROBE("pos_embedding", &model.pos_embedding.data[0],
              &gradients.values.pos_embedding.data[0]);
    ADD_PROBE("ln1_gamma", &model.blocks[0].ln1_gamma[0],
              &gradients.values.blocks[0].ln1_gamma[0]);
    ADD_PROBE("ln1_beta", &model.blocks[0].ln1_beta[0],
              &gradients.values.blocks[0].ln1_beta[0]);
    ADD_PROBE("w_q", &model.blocks[0].w_q.data[0], &gradients.values.blocks[0].w_q.data[0]);
    ADD_PROBE("w_k", &model.blocks[0].w_k.data[0], &gradients.values.blocks[0].w_k.data[0]);
    ADD_PROBE("w_v", &model.blocks[0].w_v.data[0], &gradients.values.blocks[0].w_v.data[0]);
    ADD_PROBE("w_o", &model.blocks[0].w_o.data[0], &gradients.values.blocks[0].w_o.data[0]);
    ADD_PROBE("ln2_gamma", &model.blocks[0].ln2_gamma[0],
              &gradients.values.blocks[0].ln2_gamma[0]);
    ADD_PROBE("ln2_beta", &model.blocks[0].ln2_beta[0],
              &gradients.values.blocks[0].ln2_beta[0]);
    ADD_PROBE("w_1", &model.blocks[0].w_1.data[0], &gradients.values.blocks[0].w_1.data[0]);
    ADD_PROBE("b_1", &model.blocks[0].b_1[0], &gradients.values.blocks[0].b_1[0]);
    ADD_PROBE("w_2", &model.blocks[0].w_2.data[0], &gradients.values.blocks[0].w_2.data[0]);
    ADD_PROBE("b_2", &model.blocks[0].b_2[0], &gradients.values.blocks[0].b_2[0]);
    ADD_PROBE("ln_f_gamma", &model.ln_f_gamma[0], &gradients.values.ln_f_gamma[0]);
    ADD_PROBE("ln_f_beta", &model.ln_f_beta[0], &gradients.values.ln_f_beta[0]);
    ADD_PROBE("w_out", &model.w_out.data[0], &gradients.values.w_out.data[0]);
    ADD_PROBE("b_out", &model.b_out[0], &gradients.values.b_out[0]);
#undef ADD_PROBE
    for (i = 0; i < probe_count; ++i) {
        if (!runtime_gradient_probe_matches(&probes[i], &model, tokens, &workspace,
                                            logits, upstream)) goto done;
    }
    /* Repeated token 5 must accumulate; an unused token remains exactly zero. */
    if (gradients.values.token_embedding.data[0] != 0.0f ||
        (gradients.values.token_embedding.data[10] == 0.0f &&
         gradients.values.token_embedding.data[11] == 0.0f)) goto done;
    result = ML_STATUS_OK;
done:
    mat_free(&logits); mat_free(&upstream);
    ml_transformer_workspace_free(&workspace);
    ml_transformer_gradients_free(&gradients);
    ml_transformer_free(&model);
    return result;
}

static ml_status runtime_test_backward_preserves_residual_gradient(void) {
    const ml_transformer_config cfg = { 2, 3, 1, 2 };
    const uint8_t tokens[2] = { 3u, 4u };
    ml_transformer model;
    ml_transformer_gradients gradients;
    ml_transformer_workspace workspace;
    mat_t logits = mat_alloc(2, ML_TRANSFORMER_VOCAB_SIZE);
    mat_t upstream = mat_alloc(2, ML_TRANSFORMER_VOCAB_SIZE);
    double magnitude = 0.0;
    ml_status result = ML_STATUS_ERROR;
    size_t i;

    ml_transformer_set_empty(&model);
    ml_transformer_gradients_set_empty(&gradients);
    ml_transformer_workspace_set_empty(&workspace);
    if (logits.data == NULL || upstream.data == NULL ||
        ml_transformer_init(&model, &cfg, 91u) != ML_STATUS_OK ||
        ml_transformer_gradients_init(&gradients, &cfg) != ML_STATUS_OK ||
        ml_transformer_workspace_init(&workspace, &cfg, 1, 2) != ML_STATUS_OK) goto done;
    runtime_zero_block(&model.blocks[0]);
    mat_zero(upstream);
    upstream.data[0] = 1.0f;
    upstream.data[1] = -1.0f;
    upstream.data[ML_TRANSFORMER_VOCAB_SIZE + 2u] = 0.5f;
    upstream.data[ML_TRANSFORMER_VOCAB_SIZE + 3u] = -0.5f;
    if (ml_transformer_forward(&model, tokens, 2u, 1, 2, logits, &workspace) != ML_STATUS_OK ||
        ml_transformer_backward(&model, tokens, 2u, upstream, &workspace,
                                &gradients) != ML_STATUS_OK) goto done;
    for (i = 0; i < 2u; ++i) {
        magnitude += fabs((double)gradients.values.token_embedding.data[6u + i]);
        magnitude += fabs((double)gradients.values.token_embedding.data[8u + i]);
    }
    if (magnitude > 1e-5) result = ML_STATUS_OK;
done:
    mat_free(&logits); mat_free(&upstream);
    ml_transformer_workspace_free(&workspace);
    ml_transformer_gradients_free(&gradients);
    ml_transformer_free(&model);
    return result;
}

ml_status ml_run_transformer_backward_tests(void) {
    static const runtime_test_case cases[] = {
        { "gradient-lifecycle", runtime_test_gradient_lifecycle },
        { "backward-numerical-all-parameter-classes",
          runtime_test_backward_numerical_all_parameter_classes },
        { "backward-preserves-residual-gradient",
          runtime_test_backward_preserves_residual_gradient },
    };
    return runtime_run_cases("backward", cases, sizeof(cases) / sizeof(cases[0]));
}

static ml_status runtime_test_transformer_optimizers(void) {
    const ml_transformer_config cfg = { 2, 3, 1, 2 };
    ml_transformer model;
    ml_transformer_gradients gradients;
    ml_transformer_adam_state adam;
    f32 original;
    ml_status result = ML_STATUS_ERROR;

    ml_transformer_set_empty(&model);
    ml_transformer_gradients_set_empty(&gradients);
    ml_transformer_adam_set_empty(&adam);
    if (ml_transformer_init(&model, &cfg, 11u) != ML_STATUS_OK ||
        ml_transformer_gradients_init(&gradients, &cfg) != ML_STATUS_OK ||
        ml_transformer_adam_init(&adam, &cfg) != ML_STATUS_OK) goto done;
    gradients.values.w_out.data[0] = 0.5f;
    original = model.w_out.data[0];
    if (ml_transformer_apply_sgd(&model, &gradients, 0.1f) != ML_STATUS_OK ||
        fabs((double)model.w_out.data[0] - ((double)original - 0.05)) > 1e-6) goto done;
    model.w_out.data[0] = original;
    if (ml_transformer_apply_adam(&model, &gradients, &adam, 0.1f,
                                  0.9f, 0.999f, 1e-8f) != ML_STATUS_OK ||
        adam.step != 1u || fabs((double)model.w_out.data[0] -
                               ((double)original - 0.1)) > 1e-5 ||
        ml_transformer_apply_sgd(&model, &gradients, 0.0f) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_apply_adam(&model, &gradients, &adam, 0.1f,
                                  1.0f, 0.999f, 1e-8f) !=
            ML_STATUS_INVALID_ARGUMENT) goto done;
    result = ML_STATUS_OK;
done:
    ml_transformer_adam_free(&adam);
    ml_transformer_gradients_free(&gradients);
    ml_transformer_free(&model);
    return result;
}

static int runtime_write_pattern_file(const char* path) {
    static const unsigned char pattern[] = { 'a', 'b', 'c', 'd', 'e' };
    FILE* file = fopen(path, "wb");
    size_t i;
    if (file == NULL) return 0;
    for (i = 0; i < 1024u; ++i) {
        if (fputc(pattern[i % sizeof(pattern)], file) == EOF) {
            (void)fclose(file);
            return 0;
        }
    }
    return fclose(file) == 0;
}

static int runtime_write_ambiguous_pattern_file(const char* path) {
    static const unsigned char pattern[] = { 'a', 'b', 'a', 'c' };
    FILE* file = fopen(path, "wb");
    size_t i;
    if (file == NULL) return 0;
    for (i = 0; i < 1024u; ++i) {
        if (fputc(pattern[i % sizeof(pattern)], file) == EOF) {
            (void)fclose(file);
            return 0;
        }
    }
    return fclose(file) == 0;
}

static ml_status runtime_test_transformer_training_reduces_loss(void) {
    const char* path = "ml_transformer_pattern.bin";
    ml_cli_config config;
    ml_transformer_train_context context;
    f32 initial_loss;
    f32 final_step_loss;
    f32 final_loss;
    ml_status result = ML_STATUS_ERROR;

    ml_cli_config_set_defaults(&config);
    config.mode = ML_CLI_MODE_TRAIN;
    config.arch = ML_CLI_ARCH_TRANSFORMER;
    config.data_path = path;
    config.ckpt_path = NULL;
    config.seed = 123u;
    config.steps = 120;
    config.batch = 4;
    config.n_layers = 1;
    config.d_model = 4;
    config.d_ff = 8;
    config.max_seq_len = 4;
    config.lr = 0.02;
    config.eval_every = 0;
    config.save_every = 0;
    config.optimizer = ML_CLI_OPTIMIZER_ADAM;
    ml_transformer_train_context_set_empty(&context);
    if (!runtime_write_pattern_file(path) ||
        ml_transformer_train_setup(&context, &config) != ML_STATUS_OK ||
        ml_transformer_eval_loss(&context, &config, &initial_loss) != ML_STATUS_OK ||
        ml_transformer_train_run(&context, &config, &final_step_loss) != ML_STATUS_OK ||
        ml_transformer_eval_loss(&context, &config, &final_loss) != ML_STATUS_OK) goto done;
    if (isfinite((double)initial_loss) && isfinite((double)final_step_loss) &&
        isfinite((double)final_loss) && final_loss < initial_loss * 0.6f &&
        context.completed_steps == 120u) result = ML_STATUS_OK;
done:
    ml_transformer_train_context_free(&context);
    (void)remove(path);
    return result;
}

static ml_status runtime_test_transformer_training_context_lifecycle(void) {
    const char* path = "ml_transformer_lifecycle_pattern.bin";
    const char* missing_path = "ml_transformer_lifecycle_missing.bin";
    ml_cli_config config;
    ml_transformer_train_context context;
    uint8_t* original_dataset;
    f32* original_parameters;
    f32 original_parameter;
    ml_rng original_train_rng;
    uint64_t original_steps;
    ml_status result = ML_STATUS_ERROR;

    (void)remove(missing_path);
    ml_cli_config_set_defaults(&config);
    config.mode = ML_CLI_MODE_TRAIN;
    config.arch = ML_CLI_ARCH_TRANSFORMER;
    config.data_path = path;
    config.ckpt_path = NULL;
    config.seed = 123u;
    config.steps = 2;
    config.batch = 2;
    config.n_layers = 1;
    config.d_model = 4;
    config.d_ff = 8;
    config.max_seq_len = 4;
    config.eval_every = 0;
    config.save_every = 0;
    config.optimizer = ML_CLI_OPTIMIZER_ADAM;
    ml_transformer_train_context_set_empty(&context);
    if (!runtime_write_pattern_file(path) ||
        ml_transformer_train_setup(&context, &config) != ML_STATUS_OK) goto done;

    context.completed_steps = 7u;
    original_dataset = context.dataset.tokens;
    original_parameters = context.model.w_out.data;
    original_parameter = context.model.w_out.data[0];
    original_train_rng = context.train_rng;
    original_steps = context.completed_steps;

    config.data_path = missing_path;
    if (ml_transformer_train_setup(&context, &config) == ML_STATUS_OK ||
        context.dataset.tokens != original_dataset ||
        context.model.w_out.data != original_parameters ||
        context.model.w_out.data[0] != original_parameter ||
        memcmp(&context.train_rng, &original_train_rng,
               sizeof(original_train_rng)) != 0 ||
        context.completed_steps != original_steps) goto done;

    config.data_path = path;
    config.seed = 456u;
    if (ml_transformer_train_setup(&context, &config) != ML_STATUS_OK ||
        context.dataset.tokens == NULL || context.model.w_out.data == NULL ||
        context.completed_steps != 0u ||
        context.model.w_out.data[0] == original_parameter) goto done;
    result = ML_STATUS_OK;
done:
    ml_transformer_train_context_free(&context);
    (void)remove(path);
    (void)remove(missing_path);
    return result;
}

ml_status ml_run_transformer_training_tests(void) {
    static const runtime_test_case cases[] = {
        { "optimizers", runtime_test_transformer_optimizers },
        { "context-lifecycle", runtime_test_transformer_training_context_lifecycle },
        { "training-reduces-loss", runtime_test_transformer_training_reduces_loss },
    };
    return runtime_run_cases("training", cases, sizeof(cases) / sizeof(cases[0]));
}

static int runtime_files_equal(const char* a, const char* b) {
    FILE* fa = fopen(a, "rb");
    FILE* fb = fopen(b, "rb");
    int equal = 1;
    if (fa == NULL || fb == NULL) equal = 0;
    while (equal) {
        unsigned char ba[1024];
        unsigned char bb[1024];
        size_t na = fread(ba, 1u, sizeof(ba), fa);
        size_t nb = fread(bb, 1u, sizeof(bb), fb);
        if (na != nb || memcmp(ba, bb, na) != 0) equal = 0;
        if (na < sizeof(ba)) break;
    }
    if (fa != NULL && fclose(fa) != 0) equal = 0;
    if (fb != NULL && fclose(fb) != 0) equal = 0;
    return equal;
}

static uint32_t runtime_crc32c(const unsigned char* data, size_t size) {
    uint32_t crc = UINT32_MAX;
    size_t i;
    for (i = 0u; i < size; ++i) {
        unsigned int bit;
        crc ^= data[i];
        for (bit = 0u; bit < 8u; ++bit) {
            const uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1u) ^ (UINT32_C(0x82F63B78) & mask);
        }
    }
    return ~crc;
}

static void runtime_store_u32_le(unsigned char* output, uint32_t value) {
    output[0] = (unsigned char)value;
    output[1] = (unsigned char)(value >> 8u);
    output[2] = (unsigned char)(value >> 16u);
    output[3] = (unsigned char)(value >> 24u);
}

static int runtime_read_complete_file(const char* path,
                                      unsigned char** output,
                                      size_t* output_size) {
    FILE* file = fopen(path, "rb");
    long length;
    unsigned char* data;
    if (file == NULL || fseek(file, 0L, SEEK_END) != 0 ||
        (length = ftell(file)) < 0L || fseek(file, 0L, SEEK_SET) != 0) {
        if (file != NULL) (void)fclose(file);
        return 0;
    }
    data = (unsigned char*)malloc((size_t)length);
    if (data == NULL || fread(data, 1u, (size_t)length, file) != (size_t)length ||
        fclose(file) != 0) {
        free(data);
        return 0;
    }
    *output = data;
    *output_size = (size_t)length;
    return 1;
}

static int runtime_write_complete_file(const char* path,
                                       const unsigned char* data,
                                       size_t size) {
    FILE* file = fopen(path, "wb");
    int ok;
    if (file == NULL) return 0;
    ok = fwrite(data, 1u, size, file) == size;
    if (fclose(file) != 0) ok = 0;
    return ok;
}

static int runtime_rechecksum_tezt(unsigned char* data, size_t size) {
    uint32_t checksum;
    if (data == NULL || size < 20u) return 0;
    checksum = runtime_crc32c(data + 16u, size - 20u);
    runtime_store_u32_le(data + size - 4u, checksum);
    return 1;
}

static int runtime_no_checkpoint_temporary_files(const char* path) {
    char temporary[512];
    unsigned int attempt;
    for (attempt = 0u; attempt < 16u; ++attempt) {
        FILE* file;
        if (snprintf(temporary, sizeof(temporary), "%s.tmp.%u", path, attempt) < 0) {
            return 0;
        }
        file = fopen(temporary, "rb");
        if (file != NULL) {
            (void)fclose(file);
            return 0;
        }
    }
    return 1;
}

static ml_status runtime_test_checkpoint_roundtrip(void) {
    const char* data = "ml_transformer_roundtrip_pattern.bin";
    const char* path = "ml_transformer_roundtrip.tezt";
    ml_cli_config config;
    ml_transformer_train_context context;
    ml_transformer loaded;
    ml_transformer malformed;
    f32 saved_value;
    ml_rng saved_rng;
    uint32_t discarded_rng_value;
    ml_status result = ML_STATUS_ERROR;

    ml_cli_config_set_defaults(&config);
    config.mode = ML_CLI_MODE_TRAIN;
    config.arch = ML_CLI_ARCH_TRANSFORMER;
    config.data_path = data;
    config.ckpt_path = NULL;
    config.seed = 31u;
    config.steps = 1;
    config.batch = 1;
    config.n_layers = 1;
    config.d_model = 2;
    config.d_ff = 4;
    config.max_seq_len = 2;
    config.optimizer = ML_CLI_OPTIMIZER_SGD;
    ml_transformer_train_context_set_empty(&context);
    ml_transformer_set_empty(&loaded);
    ml_transformer_set_empty(&malformed);
    if (!runtime_write_pattern_file(data) ||
        ml_transformer_train_setup(&context, &config) != ML_STATUS_OK) goto done;
    context.completed_steps = 12u;
    saved_value = context.model.token_embedding.data[0];
    saved_rng = context.train_rng;
    if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK) goto done;
    context.model.token_embedding.data[0] += 1.0f;
    context.completed_steps = 99u;
    if (!ml_rng_next_u32(&context.train_rng, &discarded_rng_value) ||
        ml_transformer_checkpoint_load(&context, &config, path) != ML_STATUS_OK ||
        context.model.token_embedding.data[0] != saved_value ||
        context.completed_steps != 12u ||
        memcmp(&context.train_rng, &saved_rng, sizeof(saved_rng)) != 0 ||
        ml_transformer_checkpoint_load_model(&loaded, path) != ML_STATUS_OK ||
        loaded.token_embedding.data[0] != saved_value) goto done;
    malformed.param_count = 1u;
    if (ml_transformer_checkpoint_load_model(&malformed, path) == ML_STATUS_OK ||
        malformed.param_count != 1u) goto done;
    malformed.param_count = 0u;
    result = ML_STATUS_OK;
done:
    ml_transformer_free(&malformed);
    ml_transformer_free(&loaded);
    ml_transformer_train_context_free(&context);
    (void)remove(data);
    (void)remove(path);
    return result;
}

static ml_status runtime_test_checkpoint_exact_resume(void) {
    const char* data = "ml_transformer_resume_pattern.bin";
    const char* split_checkpoint = "ml_transformer_resume_split.tezt";
    const char* full_final = "ml_transformer_resume_full_final.tezt";
    const char* resumed_final = "ml_transformer_resume_resumed_final.tezt";
    ml_cli_config config;
    ml_transformer_train_context full;
    ml_transformer_train_context split;
    ml_transformer_train_context resumed;
    f32 loss;
    ml_status result = ML_STATUS_ERROR;

    ml_cli_config_set_defaults(&config);
    config.mode = ML_CLI_MODE_TRAIN;
    config.arch = ML_CLI_ARCH_TRANSFORMER;
    config.data_path = data;
    config.ckpt_path = NULL;
    config.seed = 77u;
    config.steps = 6;
    config.batch = 2;
    config.n_layers = 1;
    config.d_model = 3;
    config.d_ff = 6;
    config.max_seq_len = 3;
    config.lr = 0.01;
    config.eval_every = 2;
    config.save_every = 0;
    config.optimizer = ML_CLI_OPTIMIZER_ADAM;
    ml_transformer_train_context_set_empty(&full);
    ml_transformer_train_context_set_empty(&split);
    ml_transformer_train_context_set_empty(&resumed);
    if (!runtime_write_pattern_file(data) ||
        ml_transformer_train_setup(&full, &config) != ML_STATUS_OK ||
        ml_transformer_train_run(&full, &config, &loss) != ML_STATUS_OK) goto done;
    config.steps = 3;
    if (ml_transformer_train_setup(&split, &config) != ML_STATUS_OK ||
        ml_transformer_train_run(&split, &config, &loss) != ML_STATUS_OK ||
        ml_transformer_checkpoint_save(&split, &config, split_checkpoint) != ML_STATUS_OK) goto done;
    config.ckpt_path = split_checkpoint;
    if (ml_transformer_train_setup(&resumed, &config) != ML_STATUS_OK ||
        resumed.completed_steps != 3u ||
        ml_transformer_train_run(&resumed, &config, &loss) != ML_STATUS_OK ||
        resumed.completed_steps != 6u) goto done;
    config.ckpt_path = NULL;
    if (ml_transformer_checkpoint_save(&full, &config, full_final) != ML_STATUS_OK ||
        ml_transformer_checkpoint_save(&resumed, &config, resumed_final) != ML_STATUS_OK ||
        !runtime_files_equal(full_final, resumed_final)) goto done;

    /* The next sampled batch/update must also remain identical. */
    config.steps = 1;
    if (ml_transformer_train_run(&full, &config, &loss) != ML_STATUS_OK ||
        ml_transformer_train_run(&resumed, &config, &loss) != ML_STATUS_OK ||
        ml_transformer_checkpoint_save(&full, &config, full_final) != ML_STATUS_OK ||
        ml_transformer_checkpoint_save(&resumed, &config, resumed_final) != ML_STATUS_OK ||
        !runtime_files_equal(full_final, resumed_final)) goto done;
    result = ML_STATUS_OK;
done:
    ml_transformer_train_context_free(&full);
    ml_transformer_train_context_free(&split);
    ml_transformer_train_context_free(&resumed);
    (void)remove(data); (void)remove(split_checkpoint);
    (void)remove(full_final); (void)remove(resumed_final);
    return result;
}

static ml_status runtime_test_checkpoint_rejects_wrong_and_trailing(void) {
    const char* data = "ml_transformer_checkpoint_pattern.bin";
    const char* path = "ml_transformer_checkpoint_bad.tezt";
    ml_cli_config config;
    ml_transformer_train_context context;
    ml_transformer model;
    FILE* file;
    unsigned char header[16];
    unsigned char* file_data = NULL;
    size_t file_data_size = 0u;
    long file_size;
    f32* before_pointer;
    f32 before_value;
    uint64_t before_steps;
    size_t offsets[3];
    size_t i;
    ml_status result = ML_STATUS_ERROR;

    ml_cli_config_set_defaults(&config);
    config.mode = ML_CLI_MODE_TRAIN; config.arch = ML_CLI_ARCH_TRANSFORMER;
    config.data_path = data; config.ckpt_path = NULL; config.seed = 9u;
    config.steps = 1; config.batch = 1; config.n_layers = 1;
    config.d_model = 2; config.d_ff = 4; config.max_seq_len = 2;
    config.optimizer = ML_CLI_OPTIMIZER_ADAM;
    ml_transformer_train_context_set_empty(&context);
    ml_transformer_set_empty(&model);
    if (!runtime_write_pattern_file(data) ||
        ml_transformer_train_setup(&context, &config) != ML_STATUS_OK ||
        ml_transformer_train_step(&context, &config, &before_value) != ML_STATUS_OK ||
        ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK) goto done;

    file = fopen(path, "rb");
    if (file == NULL || fread(header, 1u, sizeof(header), file) != sizeof(header) ||
        fseek(file, 0L, SEEK_END) != 0 || (file_size = ftell(file)) < 20L ||
        fclose(file) != 0) goto done;
    if (memcmp(header, "TEZT", 4u) != 0 ||
        header[4] != 2u || header[5] != 0u || header[6] != 0u || header[7] != 0u ||
        ((uint64_t)header[8] | ((uint64_t)header[9] << 8u) |
         ((uint64_t)header[10] << 16u) | ((uint64_t)header[11] << 24u) |
         ((uint64_t)header[12] << 32u) | ((uint64_t)header[13] << 40u) |
         ((uint64_t)header[14] << 48u) | ((uint64_t)header[15] << 56u)) !=
            (uint64_t)file_size - 20u) goto done;

    before_pointer = context.model.token_embedding.data;
    before_value = before_pointer[0];
    before_steps = context.completed_steps;
    offsets[0] = 20u;            /* protected dimension metadata */
    offsets[1] = 16u + 148u;     /* first serialized model value */
    offsets[2] = (size_t)file_size - 5u; /* final optimizer payload byte */
    for (i = 0u; i < sizeof(offsets) / sizeof(offsets[0]); ++i) {
        int byte;
        if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK) goto done;
        file = fopen(path, "r+b");
        if (file == NULL || fseek(file, (long)offsets[i], SEEK_SET) != 0 ||
            (byte = fgetc(file)) == EOF ||
            fseek(file, (long)offsets[i], SEEK_SET) != 0 ||
            fputc(byte ^ 0x01, file) == EOF || fclose(file) != 0) goto done;
        if (ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK ||
            context.model.token_embedding.data != before_pointer ||
            context.model.token_embedding.data[0] != before_value ||
            context.completed_steps != before_steps) goto done;
    }

    /* Valid checksums cannot make malicious dimensions or non-finite state safe. */
    if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK ||
        !runtime_read_complete_file(path, &file_data, &file_data_size) ||
        file_data_size < 16u + 148u + 4u) goto done;
    runtime_store_u32_le(file_data + 20u,
                         (uint32_t)ML_TRANSFORMER_CHECKPOINT_MAX_D_MODEL + 1u);
    if (!runtime_rechecksum_tezt(file_data, file_data_size) ||
        !runtime_write_complete_file(path, file_data, file_data_size) ||
        ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;
    free(file_data); file_data = NULL;

    if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK ||
        !runtime_read_complete_file(path, &file_data, &file_data_size)) goto done;
    runtime_store_u32_le(file_data + 16u + 148u, UINT32_C(0x7FC00000));
    if (!runtime_rechecksum_tezt(file_data, file_data_size) ||
        !runtime_write_complete_file(path, file_data, file_data_size) ||
        ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;
    free(file_data); file_data = NULL;

    if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK ||
        !runtime_read_complete_file(path, &file_data, &file_data_size)) goto done;
    runtime_store_u32_le(file_data + file_data_size - 8u, UINT32_C(0x7F800000));
    if (!runtime_rechecksum_tezt(file_data, file_data_size) ||
        !runtime_write_complete_file(path, file_data, file_data_size) ||
        ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;
    free(file_data); file_data = NULL;

    /* Model-only loads are transactional under the same corruption check. */
    if (ml_transformer_init(&model, &context.model.config, 987u) != ML_STATUS_OK) goto done;
    before_pointer = model.token_embedding.data;
    before_value = before_pointer[0];
    if (ml_transformer_checkpoint_load_model(&model, path) == ML_STATUS_OK ||
        model.token_embedding.data != before_pointer ||
        model.token_embedding.data[0] != before_value) goto done;

    /* v1 is explicitly unsupported rather than silently interpreted. */
    memset(header, 0, sizeof(header));
    memcpy(header, "TEZT", 4u);
    header[4] = 1u;
    file = fopen(path, "wb");
    if (file == NULL || fwrite(header, 1u, sizeof(header), file) != sizeof(header) ||
        fwrite("\0\0\0\0", 1u, 4u, file) != 4u || fclose(file) != 0 ||
        ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;

    /* Truncation and trailing data both violate the authenticated envelope. */
    if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK) goto done;
    file = fopen(path, "r+b");
    if (file == NULL || fseek(file, -1L, SEEK_END) != 0) goto done;
#ifdef _WIN32
    if (_chsize_s(_fileno(file), (size_t)(file_size - 1L)) != 0 ||
        fclose(file) != 0) goto done;
#else
    if (ftruncate(fileno(file), file_size - 1L) != 0 || fclose(file) != 0) goto done;
#endif
    if (ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;
    if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK) goto done;
    file = fopen(path, "ab");
    if (file == NULL || fputc(0xAA, file) == EOF || fclose(file) != 0) goto done;
    if (ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;

    /* Both a truncated envelope and a truncated payload are rejected. */
    if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK ||
        !runtime_read_complete_file(path, &file_data, &file_data_size) ||
        !runtime_write_complete_file(path, file_data, 8u) ||
        ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;
    if (!runtime_write_complete_file(path, file_data, file_data_size - 10u) ||
        ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;
    free(file_data); file_data = NULL;

    /* An oversized declared payload is rejected before model allocation. */
    memset(header, 0, sizeof(header));
    memcpy(header, "TEZT", 4u);
    header[4] = 2u;
    runtime_store_u32_le(header + 8u,
                         (uint32_t)ML_TRANSFORMER_CHECKPOINT_MAX_FILE_BYTES);
    file = fopen(path, "wb");
    if (file == NULL || fwrite(header, 1u, sizeof(header), file) != sizeof(header) ||
        fwrite("\0\0\0\0", 1u, 4u, file) != 4u || fclose(file) != 0 ||
        ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) goto done;
    result = ML_STATUS_OK;
done:
    free(file_data);
    ml_transformer_free(&model);
    ml_transformer_train_context_free(&context);
    (void)remove(data); (void)remove(path);
    return result;
}

static ml_status runtime_test_checkpoint_fault_injection(void) {
    const char* data = "ml_transformer_checkpoint_fault_pattern.bin";
    const char* path = "ml_transformer_checkpoint_fault.tezt";
    static const ml_transformer_checkpoint_fault save_faults[] = {
        ML_TRANSFORMER_CHECKPOINT_FAULT_ALLOCATE,
        ML_TRANSFORMER_CHECKPOINT_FAULT_WRITE,
        ML_TRANSFORMER_CHECKPOINT_FAULT_FLUSH,
        ML_TRANSFORMER_CHECKPOINT_FAULT_SYNC,
        ML_TRANSFORMER_CHECKPOINT_FAULT_CLOSE,
        ML_TRANSFORMER_CHECKPOINT_FAULT_REPLACE
    };
    static const ml_transformer_checkpoint_fault load_faults[] = {
        ML_TRANSFORMER_CHECKPOINT_FAULT_ALLOCATE,
        ML_TRANSFORMER_CHECKPOINT_FAULT_READ,
        ML_TRANSFORMER_CHECKPOINT_FAULT_CLOSE
    };
    ml_cli_config config;
    ml_transformer_train_context context;
    f32* model_pointer;
    f32 model_value;
    size_t i;
    ml_status result = ML_STATUS_ERROR;

    ml_cli_config_set_defaults(&config);
    config.mode = ML_CLI_MODE_TRAIN;
    config.arch = ML_CLI_ARCH_TRANSFORMER;
    config.data_path = data;
    config.ckpt_path = NULL;
    config.seed = 19u;
    config.steps = 1;
    config.batch = 1;
    config.n_layers = 1;
    config.d_model = 2;
    config.d_ff = 4;
    config.max_seq_len = 2;
    config.optimizer = ML_CLI_OPTIMIZER_ADAM;
    ml_transformer_train_context_set_empty(&context);
    if (!runtime_write_pattern_file(data) ||
        ml_transformer_train_setup(&context, &config) != ML_STATUS_OK) goto done;
    context.completed_steps = 3u;
    if (ml_transformer_checkpoint_save(&context, &config, path) != ML_STATUS_OK) goto done;

    for (i = 0u; i < sizeof(save_faults) / sizeof(save_faults[0]); ++i) {
        context.completed_steps = 4u;
        ml_transformer_checkpoint_test_set_fault(save_faults[i], 1u);
        if (ml_transformer_checkpoint_save(&context, &config, path) == ML_STATUS_OK) {
            ml_transformer_checkpoint_test_reset_fault();
            goto done;
        }
        ml_transformer_checkpoint_test_reset_fault();
        if (ml_transformer_checkpoint_load(&context, &config, path) != ML_STATUS_OK ||
            context.completed_steps != 3u ||
            !runtime_no_checkpoint_temporary_files(path)) goto done;
    }

    model_pointer = context.model.token_embedding.data;
    model_value = model_pointer[0];
    for (i = 0u; i < sizeof(load_faults) / sizeof(load_faults[0]); ++i) {
        context.completed_steps = 11u;
        ml_transformer_checkpoint_test_set_fault(load_faults[i], 1u);
        if (ml_transformer_checkpoint_load(&context, &config, path) == ML_STATUS_OK) {
            ml_transformer_checkpoint_test_reset_fault();
            goto done;
        }
        ml_transformer_checkpoint_test_reset_fault();
        if (context.completed_steps != 11u ||
            context.model.token_embedding.data != model_pointer ||
            context.model.token_embedding.data[0] != model_value) goto done;
    }
    result = ML_STATUS_OK;
done:
    ml_transformer_checkpoint_test_reset_fault();
    ml_transformer_train_context_free(&context);
    (void)remove(data);
    (void)remove(path);
    return result;
}

ml_status ml_run_transformer_checkpoint_tests(void) {
    static const runtime_test_case cases[] = {
        { "checkpoint-roundtrip", runtime_test_checkpoint_roundtrip },
        { "checkpoint-exact-resume", runtime_test_checkpoint_exact_resume },
        { "checkpoint-rejects-wrong-and-trailing",
          runtime_test_checkpoint_rejects_wrong_and_trailing },
        { "checkpoint-fault-injection", runtime_test_checkpoint_fault_injection },
    };
    return runtime_run_cases("checkpoint", cases, sizeof(cases) / sizeof(cases[0]));
}

ml_status ml_run_transformer_checkpoint_roundtrip_tests(void) {
    static const runtime_test_case cases[] = {
        { "checkpoint-roundtrip", runtime_test_checkpoint_roundtrip },
    };
    return runtime_run_cases("checkpoint roundtrip", cases,
                             sizeof(cases) / sizeof(cases[0]));
}

ml_status ml_run_transformer_checkpoint_corruption_tests(void) {
    static const runtime_test_case cases[] = {
        { "checkpoint-rejects-wrong-and-trailing",
          runtime_test_checkpoint_rejects_wrong_and_trailing },
        { "checkpoint-fault-injection", runtime_test_checkpoint_fault_injection },
    };
    return runtime_run_cases("checkpoint corruption", cases,
                             sizeof(cases) / sizeof(cases[0]));
}

ml_status ml_run_transformer_checkpoint_resume_tests(void) {
    static const runtime_test_case cases[] = {
        { "checkpoint-exact-resume", runtime_test_checkpoint_exact_resume },
    };
    return runtime_run_cases("checkpoint resume", cases,
                             sizeof(cases) / sizeof(cases[0]));
}

static int runtime_last_logit_argmax(ml_transformer* model,
                                     ml_transformer_workspace* workspace,
                                     const uint8_t* tokens,
                                     int sequence_length,
                                     int* out_token) {
    int best = 0;
    int token;
    const size_t row_offset = (size_t)(sequence_length - 1) *
                              ML_TRANSFORMER_VOCAB_SIZE;

    if (ml_transformer_forward(model, tokens, (size_t)sequence_length, 1,
                               sequence_length, workspace->logits,
                               workspace) != ML_STATUS_OK) return 0;
    for (token = 1; token < ML_TRANSFORMER_VOCAB_SIZE; ++token) {
        if (workspace->logits.data[row_offset + (size_t)token] >
            workspace->logits.data[row_offset + (size_t)best]) best = token;
    }
    *out_token = best;
    return 1;
}

static ml_status runtime_test_transformer_inference(void) {
    const char* data = "ml_transformer_infer_pattern.bin";
    const char* checkpoint = "ml_transformer_infer.tezt";
    ml_cli_config config;
    ml_transformer_train_context context;
    uint8_t first[12];
    uint8_t second[12];
    size_t first_count = 0u;
    size_t second_count = 0u;
    f32 loss;
    const char* failure_stage = "setup/train/save";
    ml_status result = ML_STATUS_ERROR;

    ml_cli_config_set_defaults(&config);
    config.mode = ML_CLI_MODE_TRAIN; config.arch = ML_CLI_ARCH_TRANSFORMER;
    config.data_path = data; config.ckpt_path = NULL; config.seed = 55u;
    config.steps = 160; config.batch = 2; config.n_layers = 1;
    config.d_model = 4; config.d_ff = 8; config.max_seq_len = 4;
    config.lr = 0.02; config.eval_every = 0; config.save_every = 0;
    config.optimizer = ML_CLI_OPTIMIZER_ADAM;
    ml_transformer_train_context_set_empty(&context);
    if (!runtime_write_ambiguous_pattern_file(data) ||
        ml_transformer_train_setup(&context, &config) != ML_STATUS_OK ||
        ml_transformer_train_run(&context, &config, &loss) != ML_STATUS_OK ||
        ml_transformer_checkpoint_save(&context, &config, checkpoint) != ML_STATUS_OK) goto done;
    ml_transformer_train_context_free(&context);

    failure_stage = "deterministic sampled generation";
    config.mode = ML_CLI_MODE_INFER;
    config.data_path = NULL;
    config.ckpt_path = checkpoint;
    config.prompt = "abc";
    config.steps = 12;
    config.temp = 0.8;
    config.topk = 3;
    config.seed = 999u;
    if (ml_transformer_generate(&config, first, sizeof(first), &first_count) != ML_STATUS_OK ||
        ml_transformer_generate(&config, second, sizeof(second), &second_count) != ML_STATUS_OK ||
        first_count != sizeof(first) || second_count != sizeof(second) ||
        memcmp(first, second, sizeof(first)) != 0) goto done;
    {
        int changed = 0;
        unsigned long seed;
        config.temp = 5.0;
        config.topk = 0;
        config.seed = 1u;
        if (ml_transformer_generate(&config, first, sizeof(first),
                                    &first_count) != ML_STATUS_OK) goto done;
        for (seed = 2u; seed <= 32u && !changed; ++seed) {
            config.seed = seed;
            if (ml_transformer_generate(&config, second, sizeof(second),
                                        &second_count) != ML_STATUS_OK) goto done;
            changed = memcmp(first, second, sizeof(first)) != 0;
        }
        if (!changed) goto done;
    }
    {
        ml_transformer check_model;
        ml_transformer_workspace check_workspace;
        int expected_token = 0;

        failure_stage = "top-k one argmax";
        ml_transformer_set_empty(&check_model);
        ml_transformer_workspace_set_empty(&check_workspace);
        if (ml_transformer_checkpoint_load_model(&check_model, checkpoint) != ML_STATUS_OK ||
            ml_transformer_workspace_init(&check_workspace, &check_model.config, 1, 3) != ML_STATUS_OK ||
            !runtime_last_logit_argmax(&check_model, &check_workspace,
                                       (const uint8_t*)"abc", 3, &expected_token)) {
            ml_transformer_workspace_free(&check_workspace);
            ml_transformer_free(&check_model);
            goto done;
        }
        config.prompt = "abc";
        config.temp = 0.8;
        config.topk = 1;
        config.seed = 1u;
        if (ml_transformer_generate(&config, first, sizeof(first), &first_count) != ML_STATUS_OK ||
            first[0] != (uint8_t)expected_token) {
            ml_transformer_workspace_free(&check_workspace);
            ml_transformer_free(&check_model);
            goto done;
        }
        config.seed = 2u;
        if (ml_transformer_generate(&config, second, sizeof(second), &second_count) != ML_STATUS_OK ||
            memcmp(first, second, sizeof(first)) != 0) {
            ml_transformer_workspace_free(&check_workspace);
            ml_transformer_free(&check_model);
            goto done;
        }
        ml_transformer_workspace_free(&check_workspace);
        ml_transformer_free(&check_model);
    }
    failure_stage = "long prompt trailing window";
    config.topk = 3;
    config.seed = 777u;
    config.prompt = "012345abc";
    if (ml_transformer_generate(&config, first, sizeof(first), &first_count) != ML_STATUS_OK) goto done;
    config.prompt = "5abc";
    if (ml_transformer_generate(&config, second, sizeof(second), &second_count) != ML_STATUS_OK ||
        memcmp(first, second, sizeof(first)) != 0) goto done;
    {
        ml_transformer_infer_stats stats = { 99u, 98u };
        size_t unchanged_count = 777u;
        size_t byte;

        failure_stage = "workspace reuse and transactional output";
        config.prompt = "5abc";
        config.steps = 12;
        memset(first, 0xA5, sizeof(first));
        if (ml_transformer_generate_bytes_with_stats(
                &config, (const uint8_t*)config.prompt, strlen(config.prompt),
                first, sizeof(first), &first_count, &stats) != ML_STATUS_OK ||
            first_count != sizeof(first) || stats.workspace_initializations != 1u ||
            stats.workspace_reuses != sizeof(first) - 1u) goto done;

        memset(second, 0x5A, sizeof(second));
        stats.workspace_initializations = 99u;
        stats.workspace_reuses = 98u;
        config.ckpt_path = "ml_transformer_missing_checkpoint.tezt";
        if (ml_transformer_generate_bytes_with_stats(
                &config, (const uint8_t*)config.prompt, strlen(config.prompt),
                second, sizeof(second), &unchanged_count, &stats) == ML_STATUS_OK ||
            unchanged_count != 777u || stats.workspace_initializations != 99u ||
            stats.workspace_reuses != 98u) goto done;
        for (byte = 0u; byte < sizeof(second); ++byte) {
            if (second[byte] != 0x5Au) goto done;
        }
        config.ckpt_path = checkpoint;
    }
    {
        uint8_t context_window[4] = { 'a', 'b', 0u, 0u };
        size_t context_length = 2u;
        static const uint8_t expected_full[4] = { 'a', 'b', 'c', 'd' };
        static const uint8_t expected_rolled[4] = { 'b', 'c', 'd', 'e' };

        failure_stage = "context growth and rollover";
        if (ml_transformer_roll_context(context_window, &context_length, 4u, 'c') != ML_STATUS_OK ||
            ml_transformer_roll_context(context_window, &context_length, 4u, 'd') != ML_STATUS_OK ||
            context_length != 4u || memcmp(context_window, expected_full, 4u) != 0 ||
            ml_transformer_roll_context(context_window, &context_length, 4u, 'e') != ML_STATUS_OK ||
            context_length != 4u || memcmp(context_window, expected_rolled, 4u) != 0 ||
            ml_transformer_roll_context(NULL, &context_length, 4u, 'x') == ML_STATUS_OK ||
            ml_transformer_roll_context(context_window, NULL, 4u, 'x') == ML_STATUS_OK ||
            ml_transformer_roll_context(context_window, &context_length, 0u, 'x') == ML_STATUS_OK) {
            goto done;
        }
    }
    failure_stage = "invalid inference arguments";
    config.temp = 0.0;
    if (ml_transformer_generate(&config, second, sizeof(second), &second_count) == ML_STATUS_OK) goto done;
    config.temp = 1.0;
    config.topk = 257;
    if (ml_transformer_generate(&config, second, sizeof(second), &second_count) == ML_STATUS_OK ||
        ml_transformer_generate_bytes(&config, (const uint8_t*)"", 0u, second,
                                      sizeof(second), &second_count) == ML_STATUS_OK) goto done;
    result = ML_STATUS_OK;
done:
    if (result != ML_STATUS_OK) {
        fprintf(stderr, "transformer inference failure stage: %s\n", failure_stage);
    }
    ml_transformer_train_context_free(&context);
    (void)remove(data); (void)remove(checkpoint);
    return result;
}

ml_status ml_run_transformer_inference_tests(void) {
    static const runtime_test_case cases[] = {
        { "autoregressive-inference", runtime_test_transformer_inference },
    };
    return runtime_run_cases("inference", cases, sizeof(cases) / sizeof(cases[0]));
}
