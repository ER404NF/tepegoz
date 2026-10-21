#include "ml_model_test.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "ml_console.h"
#include "ml_model.h"
#include "ml_rng.h"

static int near_f32(f32 a, f32 b) {
    return fabs((double)a - (double)b) < 1e-5;
}

static int model_is_empty_for_test(const ml_model* model) {
    return model != NULL &&
           model->ctx == 0 && model->d_embed == 0 && model->h_dim == 0 &&
           model->embedding.data == NULL && model->embedding.rows == 0 && model->embedding.cols == 0 &&
           model->w1.data == NULL && model->w1.rows == 0 && model->w1.cols == 0 &&
           model->b1 == NULL &&
           model->w2.data == NULL && model->w2.rows == 0 && model->w2.cols == 0 &&
           model->b2 == NULL;
}

static int activations_are_empty_for_test(const ml_model_activations* act) {
    return act != NULL && act->batch == 0 &&
           act->embed_out.data == NULL && act->embed_out.rows == 0 && act->embed_out.cols == 0 &&
           act->x_concat.data == NULL && act->x_concat.rows == 0 && act->x_concat.cols == 0 &&
           act->h.data == NULL && act->h.rows == 0 && act->h.cols == 0 &&
           act->logits.data == NULL && act->logits.rows == 0 && act->logits.cols == 0;
}

static int gradients_are_empty_for_test(const ml_model_gradients* grad) {
    return grad != NULL &&
           grad->d_embedding.data == NULL && grad->d_embedding.rows == 0 && grad->d_embedding.cols == 0 &&
           grad->d_w1.data == NULL && grad->d_w1.rows == 0 && grad->d_w1.cols == 0 &&
           grad->d_b1 == NULL &&
           grad->d_w2.data == NULL && grad->d_w2.rows == 0 && grad->d_w2.cols == 0 &&
           grad->d_b2 == NULL;
}

static int adam_is_empty_for_test(const ml_adam_state* adam) {
    return adam != NULL &&
           adam->m_embedding.data == NULL && adam->m_embedding.rows == 0 && adam->m_embedding.cols == 0 &&
           adam->v_embedding.data == NULL && adam->v_embedding.rows == 0 && adam->v_embedding.cols == 0 &&
           adam->m_w1.data == NULL && adam->m_w1.rows == 0 && adam->m_w1.cols == 0 &&
           adam->v_w1.data == NULL && adam->v_w1.rows == 0 && adam->v_w1.cols == 0 &&
           adam->m_b1 == NULL && adam->v_b1 == NULL &&
           adam->m_w2.data == NULL && adam->m_w2.rows == 0 && adam->m_w2.cols == 0 &&
           adam->v_w2.data == NULL && adam->v_w2.rows == 0 && adam->v_w2.cols == 0 &&
           adam->m_b2 == NULL && adam->v_b2 == NULL && adam->step == 0;
}

static ml_status seeded_rng(ml_rng* rng, uint32_t seed) {
    ml_rng_reset(rng);

    if (!ml_rng_seed(rng, seed)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status model_test_init_free_happy_path(void) {
    ml_model model;
    ml_rng rng;
    int i;
    int count;
    int saw_nonzero;
    f32* original_w2;

    if (seeded_rng(&rng, 42u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 4, 8, 16, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (!ml_model_is_valid(&model)) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (model.embedding.rows != ML_MODEL_VOCAB_SIZE || model.embedding.cols != 8 ||
        model.w1.rows != 4 * 8 || model.w1.cols != 16 ||
        model.w2.rows != 16 || model.w2.cols != ML_MODEL_VOCAB_SIZE) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    /* Biases must start at exactly zero. */
    for (i = 0; i < model.h_dim; ++i) {
        if (!near_f32(model.b1[i], 0.0f)) {
            ml_model_free(&model);
            return ML_STATUS_ERROR;
        }
    }

    for (i = 0; i < ML_MODEL_VOCAB_SIZE; ++i) {
        if (!near_f32(model.b2[i], 0.0f)) {
            ml_model_free(&model);
            return ML_STATUS_ERROR;
        }
    }

    /* Embedding weights must land in [-0.1, 0.1) and actually be randomized. */
    saw_nonzero = 0;
    count = model.embedding.rows * model.embedding.cols;
    for (i = 0; i < count; ++i) {
        if (model.embedding.data[i] < -0.1f || model.embedding.data[i] >= 0.1f) {
            ml_model_free(&model);
            return ML_STATUS_ERROR;
        }

        if (!near_f32(model.embedding.data[i], 0.0f)) {
            saw_nonzero = 1;
        }
    }

    if (!saw_nonzero) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    /* W1 must land in [-1/sqrt(fan_in), 1/sqrt(fan_in)). */
    {
        const f32 scale = 1.0f / sqrtf((f32)(4 * 8));

        count = model.w1.rows * model.w1.cols;
        for (i = 0; i < count; ++i) {
            if (model.w1.data[i] < -scale || model.w1.data[i] >= scale) {
                ml_model_free(&model);
                return ML_STATUS_ERROR;
            }
        }
    }

    original_w2 = model.w2.data;
    model.w2.data = model.embedding.data;
    if (ml_model_is_valid(&model)) {
        model.w2.data = original_w2;
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }
    model.w2.data = original_w2;

    ml_model_free(&model);

    if (ml_model_is_valid(&model)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status model_test_free_is_idempotent(void) {
    ml_model model;
    ml_rng rng;

    if (seeded_rng(&rng, 7u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 4, 8, 16, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    ml_model_free(&model);

    if (ml_model_is_valid(&model)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status model_test_rejects_invalid_dims(void) {
    ml_model model;
    ml_rng rng;

    if (seeded_rng(&rng, 1u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 0, 8, 16, &rng) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 4, 0, 16, &rng) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 4, 8, 0, &rng) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, -1, 8, 16, &rng) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, INT_MAX, 2, 16, &rng) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (!model_is_empty_for_test(&model)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status model_test_rejects_null_args(void) {
    ml_model model;
    ml_rng rng;

    if (seeded_rng(&rng, 1u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(NULL, 4, 8, 16, &rng) == ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 4, 8, 16, NULL) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (!model_is_empty_for_test(&model)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status model_test_init_rejects_rng_alias(void) {
    union {
        ml_model model;
        ml_rng rng;
    } alias;
    uint32_t state_before;

    if (seeded_rng(&alias.rng, 17u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    state_before = alias.rng.state;

    if (ml_model_init(&alias.model, 2, 2, 2, &alias.rng) !=
            ML_STATUS_INVALID_ARGUMENT ||
        alias.rng.state != state_before || alias.rng.initial_seed != 17u ||
        alias.rng.is_seeded != 1) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status model_test_deterministic_given_same_seed(void) {
    ml_model a;
    ml_model b;
    ml_rng rng_a;
    ml_rng rng_b;
    int i;
    int count;

    if (seeded_rng(&rng_a, 999u) != ML_STATUS_OK || seeded_rng(&rng_b, 999u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&a, 4, 8, 16, &rng_a) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&b, 4, 8, 16, &rng_b) != ML_STATUS_OK) {
        ml_model_free(&a);
        return ML_STATUS_ERROR;
    }

    count = a.embedding.rows * a.embedding.cols;
    for (i = 0; i < count; ++i) {
        if (!near_f32(a.embedding.data[i], b.embedding.data[i])) {
            ml_model_free(&a);
            ml_model_free(&b);
            return ML_STATUS_ERROR;
        }
    }

    ml_model_free(&a);
    ml_model_free(&b);
    return ML_STATUS_OK;
}

static ml_status model_test_forward_known_answer(void) {
    ml_model model;
    ml_model_activations act;
    ml_rng rng;
    uint8_t context[2];

    if (seeded_rng(&rng, 1u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    /* ctx=2, d_embed=2, h_dim=2: small enough to hand-compute every value. */
    if (ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    /* Overwrite the randomized weights with fixed, hand-chosen values. */

    /* embedding row 0 = [1, 0], row 1 = [0, 1]. */
    model.embedding.data[0 * 2 + 0] = 1.0f;
    model.embedding.data[0 * 2 + 1] = 0.0f;
    model.embedding.data[1 * 2 + 0] = 0.0f;
    model.embedding.data[1 * 2 + 1] = 1.0f;

    /*
     * context = [0, 1] -> embed_out = [[1,0],[0,1]]
     * x_concat (1 x 4) = [1, 0, 0, 1]
     */
    context[0] = 0;
    context[1] = 1;

    /*
     * w1 (4 x 2):
     * [[1, 0],
     *  [0, 1],
     *  [1, 0],
     *  [0, 1]]
     * h_pre = x_concat @ w1 = [1*1+0*0+0*1+1*0, 1*0+0*1+0*0+1*1] = [1, 1]
     */
    model.w1.data[0 * 2 + 0] = 1.0f; model.w1.data[0 * 2 + 1] = 0.0f;
    model.w1.data[1 * 2 + 0] = 0.0f; model.w1.data[1 * 2 + 1] = 1.0f;
    model.w1.data[2 * 2 + 0] = 1.0f; model.w1.data[2 * 2 + 1] = 0.0f;
    model.w1.data[3 * 2 + 0] = 0.0f; model.w1.data[3 * 2 + 1] = 1.0f;

    /* b1 = [0.5, -2.0] -> h_pre+bias = [1.5, -1.0] -> ReLU -> h = [1.5, 0.0] */
    model.b1[0] = 0.5f;
    model.b1[1] = -2.0f;

    /*
     * w2 (2 x 256): only columns 0 and 1 are nonzero. ml_model_init left
     * every entry randomized, so the rest of the matrix must be explicitly
     * zeroed first -- otherwise columns 2.. still hold random init noise.
     * w2[:,0] = [1, 1], w2[:,1] = [2, 0], all other columns 0.
     */
    mat_zero(model.w2);

    model.w2.data[0 * ML_MODEL_VOCAB_SIZE + 0] = 1.0f;
    model.w2.data[1 * ML_MODEL_VOCAB_SIZE + 0] = 1.0f;
    model.w2.data[0 * ML_MODEL_VOCAB_SIZE + 1] = 2.0f;
    model.w2.data[1 * ML_MODEL_VOCAB_SIZE + 1] = 0.0f;

    /* b2[0] = 0.1, b2[1] = -0.1, rest 0. */
    model.b2[0] = 0.1f;
    model.b2[1] = -0.1f;

    /*
     * logits[0] = h @ w2[:,0] + b2[0] = 1.5*1 + 0.0*1 + 0.1 = 1.6
     * logits[1] = h @ w2[:,1] + b2[1] = 1.5*2 + 0.0*0 - 0.1 = 2.9
     * logits[2] = 0 (w2 column 2 and b2[2] are both zero)
     */
    if (ml_model_activations_alloc(&act, &model, 1) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_forward(&model, context, &act) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(act.h.data[0], 1.5f) || !near_f32(act.h.data[1], 0.0f)) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(act.logits.data[0], 1.6f) ||
        !near_f32(act.logits.data[1], 2.9f) ||
        !near_f32(act.logits.data[2], 0.0f)) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    ml_model_activations_free(&act);
    return ML_STATUS_OK;
}

static ml_status model_test_forward_rejects_bad_args(void) {
    ml_model model;
    ml_model other_model;
    ml_model_activations act;
    ml_rng rng;
    ml_rng other_rng;
    uint8_t context[2];
    f32* original_x_concat;

    if (seeded_rng(&rng, 2u) != ML_STATUS_OK || seeded_rng(&other_rng, 5u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    /* Different ctx (3 instead of 2), so its activations would have a
     * different x_concat shape -- a genuinely detectable mismatch, unlike
     * a raw pointer's buffer length which the function cannot observe. */
    if (ml_model_init(&other_model, 3, 2, 2, &other_rng) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    context[0] = 0;
    context[1] = 1;

    if (ml_model_activations_alloc(&act, &model, 1) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        return ML_STATUS_ERROR;
    }

    /* NULL context. */
    if (ml_model_forward(&model, NULL, &act) == ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    /* act was allocated against `model` (ctx=2); using it with
     * `other_model` (ctx=3) must be rejected via the shape check. */
    if (ml_model_forward(&other_model, context, &act) == ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    act.batch = INT_MAX;
    if (ml_model_forward(&model, context, &act) != ML_STATUS_INVALID_ARGUMENT) {
        act.batch = 1;
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }
    act.batch = 1;

    original_x_concat = act.x_concat.data;
    act.x_concat.data = act.logits.data;
    if (ml_model_forward(&model, context, &act) != ML_STATUS_INVALID_ARGUMENT) {
        act.x_concat.data = original_x_concat;
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }
    act.x_concat.data = original_x_concat;

    if (ml_model_forward(&model, (const uint8_t*)act.logits.data, &act) !=
        ML_STATUS_INVALID_ARGUMENT) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    ml_model_free(&other_model);

    /* Model no longer valid after free. */
    if (ml_model_forward(&model, context, &act) == ML_STATUS_OK) {
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    ml_model_activations_free(&act);
    return ML_STATUS_OK;
}

static ml_status model_test_forward_failure_is_transactional(void) {
    ml_model model;
    ml_model_activations act;
    ml_rng rng;
    uint8_t context[2] = { 0, 1 };
    int i;

    ml_model_activations_set_empty(&act);

    if (seeded_rng(&rng, 6u) != ML_STATUS_OK ||
        ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    if (ml_model_activations_alloc(&act, &model, 1) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    mat_fill(act.embed_out, 3.0f);
    mat_fill(act.h, 4.0f);
    mat_fill(act.logits, 5.0f);
    mat_zero(model.w1);
    mat_fill(model.w2, 2.0f);
    for (i = 0; i < model.h_dim; ++i) {
        model.b1[i] = FLT_MAX;
    }
    for (i = 0; i < ML_MODEL_VOCAB_SIZE; ++i) {
        model.b2[i] = 0.0f;
    }

    if (ml_model_forward(&model, context, &act) != ML_STATUS_ERROR ||
        !near_f32(act.embed_out.data[0], 3.0f) ||
        !near_f32(act.embed_out.data[act.embed_out.rows * act.embed_out.cols - 1], 3.0f) ||
        !near_f32(act.h.data[0], 4.0f) ||
        !near_f32(act.h.data[act.h.rows * act.h.cols - 1], 4.0f) ||
        !near_f32(act.logits.data[0], 5.0f) ||
        !near_f32(act.logits.data[act.logits.rows * act.logits.cols - 1], 5.0f)) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    ml_model_activations_free(&act);
    return ML_STATUS_OK;
}

static ml_status model_test_activations_alloc_rejects_bad_args(void) {
    ml_model model;
    ml_model_activations act;
    ml_rng rng;

    if (seeded_rng(&rng, 3u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    /* batch <= 0. */
    if (ml_model_activations_alloc(&act, &model, 0) == ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    /* NULL model. */
    if (ml_model_activations_alloc(&act, NULL, 1) == ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    if (ml_model_activations_alloc(&act, &model, INT_MAX) != ML_STATUS_INVALID_ARGUMENT ||
        !activations_are_empty_for_test(&act)) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    return ML_STATUS_OK;
}

static ml_status model_test_activations_alloc_rejects_model_alias(void) {
    union {
        ml_model model;
        ml_model_activations act;
    } alias;
    ml_rng rng;
    f32* embedding_before;
    f32* w1_before;
    f32* b1_before;
    f32* w2_before;
    f32* b2_before;

    if (seeded_rng(&rng, 31u) != ML_STATUS_OK ||
        ml_model_init(&alias.model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    embedding_before = alias.model.embedding.data;
    w1_before = alias.model.w1.data;
    b1_before = alias.model.b1;
    w2_before = alias.model.w2.data;
    b2_before = alias.model.b2;

    if (ml_model_activations_alloc(&alias.act, &alias.model, 1) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !ml_model_is_valid(&alias.model) ||
        alias.model.embedding.data != embedding_before ||
        alias.model.w1.data != w1_before || alias.model.b1 != b1_before ||
        alias.model.w2.data != w2_before || alias.model.b2 != b2_before) {
        /* A corrupted model cannot be safely freed; this path intentionally
         * reports the failed preservation contract without releasing it. */
        return ML_STATUS_ERROR;
    }

    ml_model_free(&alias.model);
    return ML_STATUS_OK;
}

static void free_all_model_test_state(ml_model* model, ml_model_activations* act, ml_model_gradients* grad) {
    ml_model_free(model);
    ml_model_activations_free(act);
    ml_model_gradients_free(grad);
}

static ml_status compute_loss_only(const ml_model* model,
                                   const uint8_t* context,
                                   const uint8_t* targets,
                                   int batch,
                                   f32* out_loss) {
    ml_model_activations tmp_act;
    ml_status status;

    if (ml_model_activations_alloc(&tmp_act, model, batch) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    status = ml_model_forward(model, context, &tmp_act);

    if (status == ML_STATUS_OK) {
        status = mat_softmax_rowwise_inplace(tmp_act.logits);
    }

    if (status == ML_STATUS_OK) {
        status = mat_cross_entropy_loss_from_probs(tmp_act.logits, targets, (size_t)batch, out_loss);
    }

    ml_model_activations_free(&tmp_act);
    return status;
}

/*
 * Central-difference numerical gradient check for one scalar parameter:
 * perturb it by +-eps, measure the resulting loss change, and compare the
 * finite-difference estimate against the analytic gradient within tol.
 */
static ml_status numeric_grad_check(ml_model* model,
                                    const uint8_t* context,
                                    const uint8_t* targets,
                                    int batch,
                                    f32* param_ptr,
                                    f32 analytic_grad,
                                    f32 eps,
                                    f32 tol) {
    const f32 original = *param_ptr;
    f32 loss_plus;
    f32 loss_minus;
    f32 numeric_grad;

    *param_ptr = original + eps;
    if (compute_loss_only(model, context, targets, batch, &loss_plus) != ML_STATUS_OK) {
        *param_ptr = original;
        return ML_STATUS_ERROR;
    }

    *param_ptr = original - eps;
    if (compute_loss_only(model, context, targets, batch, &loss_minus) != ML_STATUS_OK) {
        *param_ptr = original;
        return ML_STATUS_ERROR;
    }

    *param_ptr = original;

    numeric_grad = (loss_plus - loss_minus) / (2.0f * eps);

    if (fabs((double)numeric_grad - (double)analytic_grad) > (double)tol) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status model_test_backward_numerical_gradient_check(void) {
    ml_model model;
    ml_model_activations act;
    ml_model_gradients grad;
    ml_rng rng;
    uint8_t context[4];
    uint8_t targets[2];
    f32 loss;
    const f32 eps = 1e-3f;
    const f32 tol = 5e-2f;
    int i;

    if (seeded_rng(&rng, 123u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    /* ctx=2, d_embed=2, h_dim=3, batch=2: small enough to check every
     * relevant entry quickly, big enough to exercise real matrix shapes. */
    if (ml_model_init(&model, 2, 2, 3, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    context[0] = 0; context[1] = 1; /* batch row 0 */
    context[2] = 2; context[3] = 0; /* batch row 1 */
    targets[0] = 5;
    targets[1] = 10;

    if (ml_model_activations_alloc(&act, &model, 2) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    if (ml_model_forward(&model, context, &act) != ML_STATUS_OK) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    if (ml_model_backward(&model, &act, context, targets, &grad, &loss) != ML_STATUS_OK) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    /* Every entry of w1 and b1 (small tensors, cheap to check exhaustively). */
    for (i = 0; i < model.w1.rows * model.w1.cols; ++i) {
        if (numeric_grad_check(&model, context, targets, 2, &model.w1.data[i], grad.d_w1.data[i], eps, tol)
            != ML_STATUS_OK) {
            free_all_model_test_state(&model, &act, &grad);
            return ML_STATUS_ERROR;
        }
    }

    for (i = 0; i < model.h_dim; ++i) {
        if (numeric_grad_check(&model, context, targets, 2, &model.b1[i], grad.d_b1[i], eps, tol)
            != ML_STATUS_OK) {
            free_all_model_test_state(&model, &act, &grad);
            return ML_STATUS_ERROR;
        }
    }

    /* Embedding rows actually touched by context (bytes 0, 1, 2). */
    {
        const uint8_t touched[3] = { 0, 1, 2 };
        int t;

        for (t = 0; t < 3; ++t) {
            const int row = touched[t];
            int c;

            for (c = 0; c < model.d_embed; ++c) {
                const int idx = row * model.d_embed + c;

                if (numeric_grad_check(&model, context, targets, 2,
                                       &model.embedding.data[idx], grad.d_embedding.data[idx], eps, tol)
                    != ML_STATUS_OK) {
                    free_all_model_test_state(&model, &act, &grad);
                    return ML_STATUS_ERROR;
                }
            }
        }
    }

    /* An untouched embedding row must get exactly zero analytic gradient:
     * mat_embedding_backward never scatters into rows outside `indices`. */
    {
        const int row = 200;
        int c;

        for (c = 0; c < model.d_embed; ++c) {
            const int idx = row * model.d_embed + c;

            if (!near_f32(grad.d_embedding.data[idx], 0.0f)) {
                free_all_model_test_state(&model, &act, &grad);
                return ML_STATUS_ERROR;
            }
        }
    }

    /* Sample w2/b2 at both target classes plus a few arbitrary columns
     * (every class gets some gradient under softmax, not just targets). */
    {
        const int cols_to_check[5] = { 5, 10, 0, 100, 255 };
        int k;

        for (k = 0; k < 5; ++k) {
            const int col = cols_to_check[k];
            int r;

            if (numeric_grad_check(&model, context, targets, 2, &model.b2[col], grad.d_b2[col], eps, tol)
                != ML_STATUS_OK) {
                free_all_model_test_state(&model, &act, &grad);
                return ML_STATUS_ERROR;
            }

            for (r = 0; r < model.h_dim; ++r) {
                const int idx = r * ML_MODEL_VOCAB_SIZE + col;

                if (numeric_grad_check(&model, context, targets, 2,
                                       &model.w2.data[idx], grad.d_w2.data[idx], eps, tol)
                    != ML_STATUS_OK) {
                    free_all_model_test_state(&model, &act, &grad);
                    return ML_STATUS_ERROR;
                }
            }
        }
    }

    act.batch = INT_MAX;
    if (ml_model_backward(&model, &act, context, targets, &grad, &loss) !=
        ML_STATUS_INVALID_ARGUMENT) {
        act.batch = 2;
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }
    act.batch = 2;

    free_all_model_test_state(&model, &act, &grad);
    return ML_STATUS_OK;
}

static ml_status model_test_gradients_alloc_free_contract(void) {
    ml_model model;
    ml_model_gradients grad;
    ml_rng rng;

    if (seeded_rng(&rng, 55u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 3, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (!ml_model_gradients_is_valid(&grad, &model)) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    /* Freshly allocated gradients must start at zero. */
    if (!near_f32(grad.d_w1.data[0], 0.0f) || !near_f32(grad.d_b1[0], 0.0f) ||
        !near_f32(grad.d_w2.data[0], 0.0f) || !near_f32(grad.d_b2[0], 0.0f) ||
        !near_f32(grad.d_embedding.data[0], 0.0f)) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    ml_model_gradients_free(&grad);
    ml_model_gradients_free(&grad); /* idempotent double-free */

    if (ml_model_gradients_is_valid(&grad, &model)) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    return ML_STATUS_OK;
}

static ml_status model_test_backward_failure_is_transactional(void) {
    ml_model model;
    ml_model_activations act;
    ml_model_gradients grad;
    ml_rng rng;
    uint8_t context[2] = { 0, 1 };
    uint8_t targets[1] = { 5 };
    f32 loss = 11.0f;
    f32 original_logit;
    f32* original_d_b2;
    int c;

    ml_model_activations_set_empty(&act);
    ml_model_gradients_set_empty(&grad);

    if (seeded_rng(&rng, 54u) != ML_STATUS_OK ||
        ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    if (ml_model_activations_alloc(&act, &model, 1) != ML_STATUS_OK ||
        ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }
    if (ml_model_forward(&model, context, &act) != ML_STATUS_OK) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    original_logit = act.logits.data[0];
    original_d_b2 = grad.d_b2;
    grad.d_b2 = act.logits.data;
    if (ml_model_backward(&model, &act, context, targets, &grad, &loss) !=
            ML_STATUS_INVALID_ARGUMENT ||
        act.logits.data[0] != original_logit || loss != 11.0f) {
        grad.d_b2 = original_d_b2;
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }
    grad.d_b2 = original_d_b2;

    mat_zero(act.logits);
    mat_fill(grad.d_embedding, 7.0f);
    mat_fill(grad.d_w1, 7.0f);
    mat_fill(grad.d_w2, 7.0f);
    for (c = 0; c < model.h_dim; ++c) {
        grad.d_b1[c] = 7.0f;
    }
    for (c = 0; c < ML_MODEL_VOCAB_SIZE; ++c) {
        grad.d_b2[c] = 7.0f;
        model.w2.data[c] = (c == (int)targets[0]) ? -FLT_MAX : FLT_MAX;
    }

    if (ml_model_backward(&model, &act, context, targets, &grad, &loss) != ML_STATUS_ERROR ||
        !near_f32(act.logits.data[0], 0.0f) ||
        !near_f32(act.logits.data[ML_MODEL_VOCAB_SIZE - 1], 0.0f) ||
        !near_f32(grad.d_embedding.data[0], 7.0f) ||
        !near_f32(grad.d_w1.data[0], 7.0f) || !near_f32(grad.d_b1[0], 7.0f) ||
        !near_f32(grad.d_w2.data[0], 7.0f) || !near_f32(grad.d_b2[0], 7.0f) ||
        !near_f32(loss, 11.0f)) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    free_all_model_test_state(&model, &act, &grad);
    return ML_STATUS_OK;
}

static ml_status model_test_gradients_alloc_rejects_bad_args(void) {
    ml_model model;
    ml_model_gradients grad;
    ml_rng rng;

    if (seeded_rng(&rng, 66u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 3, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, NULL) != ML_STATUS_INVALID_ARGUMENT ||
        !gradients_are_empty_for_test(&grad)) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(NULL, &model) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    return ML_STATUS_OK;
}

static ml_status model_test_gradients_alloc_rejects_model_alias(void) {
    union {
        ml_model model;
        ml_model_gradients grad;
    } alias;
    ml_rng rng;
    f32* embedding_before;
    f32* w1_before;
    f32* b1_before;
    f32* w2_before;
    f32* b2_before;

    if (seeded_rng(&rng, 67u) != ML_STATUS_OK ||
        ml_model_init(&alias.model, 2, 2, 3, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    embedding_before = alias.model.embedding.data;
    w1_before = alias.model.w1.data;
    b1_before = alias.model.b1;
    w2_before = alias.model.w2.data;
    b2_before = alias.model.b2;

    if (ml_model_gradients_alloc(&alias.grad, &alias.model) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !ml_model_is_valid(&alias.model) ||
        alias.model.embedding.data != embedding_before ||
        alias.model.w1.data != w1_before || alias.model.b1 != b1_before ||
        alias.model.w2.data != w2_before || alias.model.b2 != b2_before) {
        /* A corrupted model cannot be safely freed; report the preservation
         * failure without attempting to release it. */
        return ML_STATUS_ERROR;
    }

    ml_model_free(&alias.model);
    return ML_STATUS_OK;
}

static ml_status model_test_apply_gradients_known_answer(void) {
    ml_model model;
    ml_model_gradients grad;
    ml_rng rng;

    if (seeded_rng(&rng, 77u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    model.w1.data[0] = 1.0f;
    grad.d_w1.data[0] = 4.0f;

    model.b1[0] = 2.0f;
    grad.d_b1[0] = 1.0f;

    model.w2.data[0] = 3.0f;
    grad.d_w2.data[0] = 2.0f;

    model.b2[0] = 5.0f;
    grad.d_b2[0] = 0.5f;

    model.embedding.data[0] = 0.2f;
    grad.d_embedding.data[0] = 0.1f;

    if (ml_model_apply_gradients(&model, &grad, 0.1f) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    /*
     * param -= lr * grad, lr = 0.1:
     * w1:        1.0 - 0.1*4.0 = 0.6
     * b1:        2.0 - 0.1*1.0 = 1.9
     * w2:        3.0 - 0.1*2.0 = 2.8
     * b2:        5.0 - 0.1*0.5 = 4.95
     * embedding: 0.2 - 0.1*0.1 = 0.19
     */
    if (!near_f32(model.w1.data[0], 0.6f) ||
        !near_f32(model.b1[0], 1.9f) ||
        !near_f32(model.w2.data[0], 2.8f) ||
        !near_f32(model.b2[0], 4.95f) ||
        !near_f32(model.embedding.data[0], 0.19f)) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    ml_model_gradients_free(&grad);
    return ML_STATUS_OK;
}

static ml_status model_test_apply_gradients_rejects_bad_args(void) {
    ml_model model;
    ml_model other_model;
    ml_model_gradients grad;
    ml_rng rng;
    ml_rng other_rng;
    f32 original_param;
    f32* original_grad_w2;

    if (seeded_rng(&rng, 88u) != ML_STATUS_OK || seeded_rng(&other_rng, 89u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    /* Different h_dim, so grad allocated for it has a shape mismatch
     * against `model`. */
    if (ml_model_init(&other_model, 2, 2, 5, &other_rng) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        return ML_STATUS_ERROR;
    }

    /* lr <= 0. */
    if (ml_model_apply_gradients(&model, &grad, 0.0f) == ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    if (ml_model_apply_gradients(&model, &grad, -0.1f) == ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    if (ml_model_apply_gradients(&model, &grad, INFINITY) == ML_STATUS_OK ||
        ml_model_apply_gradients(&model, &grad, NAN) == ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    original_param = model.embedding.data[0];
    grad.d_embedding.data[0] = NAN;
    if (ml_model_apply_gradients(&model, &grad, 0.1f) != ML_STATUS_INVALID_STATE ||
        !near_f32(model.embedding.data[0], original_param)) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }
    grad.d_embedding.data[0] = 0.0f;

    original_param = model.embedding.data[0];
    model.w2.data[0] = FLT_MAX;
    grad.d_w2.data[0] = -FLT_MAX;
    if (ml_model_apply_gradients(&model, &grad, 2.0f) != ML_STATUS_INVALID_STATE ||
        model.embedding.data[0] != original_param || model.w2.data[0] != FLT_MAX) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }
    model.w2.data[0] = 0.0f;
    grad.d_w2.data[0] = 0.0f;

    original_grad_w2 = grad.d_w2.data;
    grad.d_w2.data = model.embedding.data;
    original_param = model.embedding.data[0];
    if (ml_model_gradients_is_valid(&grad, &model) ||
        ml_model_apply_gradients(&model, &grad, 0.1f) != ML_STATUS_INVALID_ARGUMENT ||
        model.embedding.data[0] != original_param) {
        grad.d_w2.data = original_grad_w2;
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }
    grad.d_w2.data = original_grad_w2;

    /* grad allocated against a differently-shaped model. */
    if (ml_model_apply_gradients(&other_model, &grad, 0.1f) == ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    ml_model_free(&other_model);
    ml_model_gradients_free(&grad);
    return ML_STATUS_OK;
}

static ml_status model_test_one_sgd_step_reduces_loss(void) {
    ml_model model;
    ml_model_activations act;
    ml_model_gradients grad;
    ml_rng rng;
    uint8_t context[4];
    uint8_t targets[2];
    f32 loss_before;
    f32 loss_after;

    if (seeded_rng(&rng, 321u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 3, 4, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    context[0] = 3;  context[1] = 7;
    context[2] = 12; context[3] = 3;
    targets[0] = 20;
    targets[1] = 40;

    if (ml_model_activations_alloc(&act, &model, 2) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    if (ml_model_forward(&model, context, &act) != ML_STATUS_OK) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    if (ml_model_backward(&model, &act, context, targets, &grad, &loss_before) != ML_STATUS_OK) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    if (ml_model_apply_gradients(&model, &grad, 0.05f) != ML_STATUS_OK) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    if (compute_loss_only(&model, context, targets, 2, &loss_after) != ML_STATUS_OK) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    if (!(loss_after < loss_before)) {
        free_all_model_test_state(&model, &act, &grad);
        return ML_STATUS_ERROR;
    }

    free_all_model_test_state(&model, &act, &grad);
    return ML_STATUS_OK;
}

static ml_status models_have_identical_params(const ml_model* a, const ml_model* b) {
    int i;
    int count;

    if (a->ctx != b->ctx || a->d_embed != b->d_embed || a->h_dim != b->h_dim) {
        return ML_STATUS_ERROR;
    }

    count = a->embedding.rows * a->embedding.cols;
    for (i = 0; i < count; ++i) {
        if (!near_f32(a->embedding.data[i], b->embedding.data[i])) {
            return ML_STATUS_ERROR;
        }
    }

    count = a->w1.rows * a->w1.cols;
    for (i = 0; i < count; ++i) {
        if (!near_f32(a->w1.data[i], b->w1.data[i])) {
            return ML_STATUS_ERROR;
        }
    }

    for (i = 0; i < a->h_dim; ++i) {
        if (!near_f32(a->b1[i], b->b1[i])) {
            return ML_STATUS_ERROR;
        }
    }

    count = a->w2.rows * a->w2.cols;
    for (i = 0; i < count; ++i) {
        if (!near_f32(a->w2.data[i], b->w2.data[i])) {
            return ML_STATUS_ERROR;
        }
    }

    for (i = 0; i < ML_MODEL_VOCAB_SIZE; ++i) {
        if (!near_f32(a->b2[i], b->b2[i])) {
            return ML_STATUS_ERROR;
        }
    }

    return ML_STATUS_OK;
}

static ml_status model_test_checkpoint_round_trip(void) {
    const char* path = "ml_model_test_ckpt.bin";
    ml_model original;
    ml_model loaded;
    ml_model_activations act_a;
    ml_model_activations act_b;
    ml_rng rng;
    uint8_t context[2];

    if (seeded_rng(&rng, 500u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&original, 2, 3, 4, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&original, path) != ML_STATUS_OK) {
        ml_model_free(&original);
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_model_set_empty(&loaded);
    if (ml_model_load_checkpoint(&loaded, path) != ML_STATUS_OK) {
        ml_model_free(&original);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (!ml_model_is_valid(&loaded)) {
        ml_model_free(&original);
        ml_model_free(&loaded);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (models_have_identical_params(&original, &loaded) != ML_STATUS_OK) {
        ml_model_free(&original);
        ml_model_free(&loaded);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* Forward-pass output must be identical too, not just the raw params. */
    context[0] = 3;
    context[1] = 9;

    if (ml_model_activations_alloc(&act_a, &original, 1) != ML_STATUS_OK) {
        ml_model_free(&original);
        ml_model_free(&loaded);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_model_activations_alloc(&act_b, &loaded, 1) != ML_STATUS_OK) {
        ml_model_free(&original);
        ml_model_free(&loaded);
        ml_model_activations_free(&act_a);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_model_forward(&original, context, &act_a) != ML_STATUS_OK ||
        ml_model_forward(&loaded, context, &act_b) != ML_STATUS_OK) {
        ml_model_free(&original);
        ml_model_free(&loaded);
        ml_model_activations_free(&act_a);
        ml_model_activations_free(&act_b);
        remove(path);
        return ML_STATUS_ERROR;
    }

    {
        int i;

        for (i = 0; i < ML_MODEL_VOCAB_SIZE; ++i) {
            if (!near_f32(act_a.logits.data[i], act_b.logits.data[i])) {
                ml_model_free(&original);
                ml_model_free(&loaded);
                ml_model_activations_free(&act_a);
                ml_model_activations_free(&act_b);
                remove(path);
                return ML_STATUS_ERROR;
            }
        }
    }

    ml_model_free(&original);
    ml_model_free(&loaded);
    ml_model_activations_free(&act_a);
    ml_model_activations_free(&act_b);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status model_test_checkpoint_replaces_existing_via_temp_file(void) {
    const char* path = "ml_model_test_ckpt_replace.bin";
    const char* temp_path = "ml_model_test_ckpt_replace.bin.tmp";
    ml_model first;
    ml_model second;
    ml_model loaded;
    ml_rng first_rng;
    ml_rng second_rng;
    FILE* leftover;

    if (seeded_rng(&first_rng, 510u) != ML_STATUS_OK ||
        seeded_rng(&second_rng, 511u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&first, 2, 3, 4, &first_rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&second, 2, 3, 4, &second_rng) != ML_STATUS_OK) {
        ml_model_free(&first);
        return ML_STATUS_ERROR;
    }

    ml_model_set_empty(&loaded);

    if (ml_model_save_checkpoint(&first, path) != ML_STATUS_OK ||
        ml_model_save_checkpoint(&second, path) != ML_STATUS_OK) {
        ml_model_free(&first);
        ml_model_free(&second);
        remove(path);
        remove(temp_path);
        return ML_STATUS_ERROR;
    }

    if (ml_model_load_checkpoint(&loaded, path) != ML_STATUS_OK ||
        models_have_identical_params(&second, &loaded) != ML_STATUS_OK) {
        ml_model_free(&first);
        ml_model_free(&second);
        ml_model_free(&loaded);
        remove(path);
        remove(temp_path);
        return ML_STATUS_ERROR;
    }

    leftover = fopen(temp_path, "rb");
    if (leftover != NULL) {
        fclose(leftover);
        ml_model_free(&first);
        ml_model_free(&second);
        ml_model_free(&loaded);
        remove(path);
        remove(temp_path);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&first);
    ml_model_free(&second);
    ml_model_free(&loaded);
    remove(path);
    return ML_STATUS_OK;
}

#ifdef _WIN32
typedef struct {
    ml_model model;
    HANDLE start;
    ml_status status;
} checkpoint_writer;

static DWORD WINAPI checkpoint_writer_run(LPVOID argument) {
    checkpoint_writer* writer = (checkpoint_writer*)argument;
    int i;
    if (WaitForSingleObject(writer->start, INFINITE) != WAIT_OBJECT_0) {
        return 1;
    }
    for (i = 0; i < 32; ++i) {
        writer->status = ml_model_save_checkpoint(&writer->model, "ml_model_test_concurrent.bin");
        if (writer->status != ML_STATUS_OK) {
            return 1;
        }
    }
    return 0;
}

static ml_status model_test_checkpoint_concurrent_writers(void) {
    checkpoint_writer writers[4];
    HANDLE threads[4] = {NULL, NULL, NULL, NULL};
    HANDLE start = CreateEventA(NULL, TRUE, FALSE, NULL);
    ml_model loaded;
    ml_rng rng;
    ml_status status = ML_STATUS_ERROR;
    int i;
    int matches = 0;

    ml_model_set_empty(&loaded);
    for (i = 0; i < 4; ++i) {
        ml_model_set_empty(&writers[i].model);
        writers[i].start = start;
        writers[i].status = ML_STATUS_ERROR;
    }
    if (start == NULL) {
        goto cleanup;
    }
    for (i = 0; i < 4; ++i) {
        if (seeded_rng(&rng, (uint32_t)(530 + i)) != ML_STATUS_OK ||
            ml_model_init(&writers[i].model, 2, 2 + i, 3 + i, &rng) != ML_STATUS_OK) {
            goto cleanup;
        }
        threads[i] = CreateThread(NULL, 0, checkpoint_writer_run, &writers[i], 0, NULL);
        if (threads[i] == NULL) {
            goto cleanup;
        }
    }
    SetEvent(start);
    if (WaitForMultipleObjects(4, threads, TRUE, INFINITE) != WAIT_OBJECT_0) {
        goto cleanup;
    }
    for (i = 0; i < 4; ++i) {
        if (writers[i].status != ML_STATUS_OK) {
            goto cleanup;
        }
    }
    if (ml_model_load_checkpoint(&loaded, "ml_model_test_concurrent.bin") != ML_STATUS_OK) {
        goto cleanup;
    }
    for (i = 0; i < 4; ++i) {
        if (models_have_identical_params(&writers[i].model, &loaded) == ML_STATUS_OK) {
            ++matches;
        }
    }
    if (matches == 1) {
        status = ML_STATUS_OK;
    }
cleanup:
    if (start != NULL) {
        SetEvent(start);
    }
    for (i = 0; i < 4; ++i) {
        if (threads[i] != NULL) {
            WaitForSingleObject(threads[i], INFINITE);
            CloseHandle(threads[i]);
        }
        ml_model_free(&writers[i].model);
    }
    if (start != NULL) {
        CloseHandle(start);
    }
    ml_model_free(&loaded);
    remove("ml_model_test_concurrent.bin");
    return status;
}
#endif

static ml_status model_test_checkpoint_preserves_other_staging_files(void) {
    const char* path = "ml_model_test_staging.bin";
    const char* staging[] = {"ml_model_test_staging.bin.tmp", "ml_model_test_staging.bin.tmp.0"};
    const char sentinel[] = "another writer's data";
    char buffer[sizeof(sentinel)];
    ml_model model;
    ml_model loaded;
    ml_rng rng;
    ml_status status = ML_STATUS_ERROR;
    size_t i;

    ml_model_set_empty(&model);
    ml_model_set_empty(&loaded);
    if (seeded_rng(&rng, 529u) != ML_STATUS_OK ||
        ml_model_init(&model, 2, 3, 4, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    for (i = 0; i < 2u; ++i) {
        FILE* file = fopen(staging[i], "wb");
        size_t written;
        if (file == NULL) {
            goto cleanup;
        }
        written = fwrite(sentinel, 1u, sizeof(sentinel), file);
        if (fclose(file) != 0 || written != sizeof(sentinel)) {
            goto cleanup;
        }
    }
    if (ml_model_save_checkpoint(&model, path) != ML_STATUS_OK ||
        ml_model_load_checkpoint(&loaded, path) != ML_STATUS_OK ||
        models_have_identical_params(&model, &loaded) != ML_STATUS_OK) {
        goto cleanup;
    }
    for (i = 0; i < 2u; ++i) {
        FILE* file = fopen(staging[i], "rb");
        size_t got;
        if (file == NULL) {
            goto cleanup;
        }
        got = fread(buffer, 1u, sizeof(buffer), file);
        if (fclose(file) != 0 || got != sizeof(sentinel) ||
            memcmp(buffer, sentinel, sizeof(sentinel)) != 0) {
            goto cleanup;
        }
    }
    status = ML_STATUS_OK;
cleanup:
    ml_model_free(&model);
    ml_model_free(&loaded);
    remove(path);
    for (i = 0; i < 2u; ++i) {
        remove(staging[i]);
    }
    return status;
}

static ml_status model_test_checkpoint_load_is_transactional(void) {
    const char* first_path = "ml_model_test_ckpt_load_first.bin";
    const char* second_path = "ml_model_test_ckpt_load_second.bin";
    const char* bad_path = "ml_model_test_ckpt_load_bad.bin";
    ml_model first;
    ml_model second;
    ml_model destination;
    ml_model invalid_destination;
    ml_rng first_rng;
    ml_rng second_rng;
    FILE* bad_file;
    unsigned char zeros[20] = { 0 };

    if (seeded_rng(&first_rng, 520u) != ML_STATUS_OK ||
        seeded_rng(&second_rng, 521u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&first, 2, 3, 4, &first_rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&second, 2, 3, 4, &second_rng) != ML_STATUS_OK) {
        ml_model_free(&first);
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&first, first_path) != ML_STATUS_OK ||
        ml_model_save_checkpoint(&second, second_path) != ML_STATUS_OK) {
        ml_model_free(&first);
        ml_model_free(&second);
        remove(first_path);
        remove(second_path);
        return ML_STATUS_ERROR;
    }

    bad_file = fopen(bad_path, "wb");
    if (bad_file == NULL) {
        ml_model_free(&first);
        ml_model_free(&second);
        remove(first_path);
        remove(second_path);
        remove(bad_path);
        return ML_STATUS_ERROR;
    }

    if (fwrite(zeros, 1u, sizeof(zeros), bad_file) != sizeof(zeros)) {
        fclose(bad_file);
        ml_model_free(&first);
        ml_model_free(&second);
        remove(first_path);
        remove(second_path);
        remove(bad_path);
        return ML_STATUS_ERROR;
    }

    if (fclose(bad_file) != 0) {
        ml_model_free(&first);
        ml_model_free(&second);
        remove(first_path);
        remove(second_path);
        remove(bad_path);
        return ML_STATUS_ERROR;
    }

    ml_model_set_empty(&destination);
    if (ml_model_load_checkpoint(&destination, first_path) != ML_STATUS_OK ||
        models_have_identical_params(&first, &destination) != ML_STATUS_OK) {
        ml_model_free(&first);
        ml_model_free(&second);
        ml_model_free(&destination);
        remove(first_path);
        remove(second_path);
        remove(bad_path);
        return ML_STATUS_ERROR;
    }

    /* A successful second load replaces the already-owned destination. */
    if (ml_model_load_checkpoint(&destination, second_path) != ML_STATUS_OK ||
        models_have_identical_params(&second, &destination) != ML_STATUS_OK) {
        ml_model_free(&first);
        ml_model_free(&second);
        ml_model_free(&destination);
        remove(first_path);
        remove(second_path);
        remove(bad_path);
        return ML_STATUS_ERROR;
    }

    /* A corrupt replacement must leave the current valid model untouched. */
    if (ml_model_load_checkpoint(&destination, bad_path) == ML_STATUS_OK ||
        models_have_identical_params(&second, &destination) != ML_STATUS_OK) {
        ml_model_free(&first);
        ml_model_free(&second);
        ml_model_free(&destination);
        remove(first_path);
        remove(second_path);
        remove(bad_path);
        return ML_STATUS_ERROR;
    }

    ml_model_set_empty(&invalid_destination);
    invalid_destination.ctx = 1;
    if (ml_model_load_checkpoint(&invalid_destination, first_path) != ML_STATUS_INVALID_STATE ||
        invalid_destination.ctx != 1 || invalid_destination.embedding.data != NULL) {
        ml_model_free(&first);
        ml_model_free(&second);
        ml_model_free(&destination);
        remove(first_path);
        remove(second_path);
        remove(bad_path);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&first);
    ml_model_free(&second);
    ml_model_free(&destination);
    remove(first_path);
    remove(second_path);
    remove(bad_path);
    return ML_STATUS_OK;
}

static ml_status model_test_checkpoint_rejects_bad_files(void) {
    const char* missing_path = "ml_model_test_ckpt_missing.bin";
    const char* bad_magic_path = "ml_model_test_ckpt_bad_magic.bin";
    const char* truncated_path = "ml_model_test_ckpt_truncated.bin";
    const char* nan_path = "ml_model_test_ckpt_nan.bin";
    const char* trailing_path = "ml_model_test_ckpt_trailing.bin";
    ml_model model;
    ml_model original;
    ml_rng rng;
    FILE* file;

    ml_model_set_empty(&model);

    /* Missing file. */
    if (ml_model_load_checkpoint(&model, missing_path) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    /* Bad magic: 20 zero bytes is neither a valid header nor valid data. */
    file = fopen(bad_magic_path, "wb");
    if (file == NULL) {
        return ML_STATUS_ERROR;
    }
    {
        unsigned char zeros[20] = { 0 };

        fwrite(zeros, 1, sizeof(zeros), file);
    }
    fclose(file);

    if (ml_model_load_checkpoint(&model, bad_magic_path) == ML_STATUS_OK) {
        ml_model_free(&model);
        remove(bad_magic_path);
        return ML_STATUS_ERROR;
    }
    remove(bad_magic_path);

    /* Truncated: valid header claiming real dimensions, but no data
     * follows -- a real checkpoint would have many more bytes. */
    if (seeded_rng(&rng, 501u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&original, 2, 3, 4, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&original, truncated_path) != ML_STATUS_OK) {
        ml_model_free(&original);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&original);

    /* Truncate the saved file down to just past its header. */
    {
        FILE* full = fopen(truncated_path, "rb");
        unsigned char header_bytes[20];
        FILE* short_file;

        if (full == NULL || fread(header_bytes, 1, sizeof(header_bytes), full) != sizeof(header_bytes)) {
            if (full != NULL) {
                fclose(full);
            }
            remove(truncated_path);
            return ML_STATUS_ERROR;
        }
        fclose(full);

        short_file = fopen(truncated_path, "wb");
        if (short_file == NULL) {
            remove(truncated_path);
            return ML_STATUS_ERROR;
        }
        fwrite(header_bytes, 1, sizeof(header_bytes), short_file);
        fclose(short_file);
    }

    if (ml_model_load_checkpoint(&model, truncated_path) == ML_STATUS_OK) {
        ml_model_free(&model);
        remove(truncated_path);
        return ML_STATUS_ERROR;
    }
    remove(truncated_path);

    /* Non-finite value injected into an otherwise well-formed checkpoint. */
    if (seeded_rng(&rng, 502u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&original, 2, 3, 4, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&original, nan_path) != ML_STATUS_OK) {
        ml_model_free(&original);
        return ML_STATUS_ERROR;
    }
    ml_model_free(&original);

    {
        FILE* corrupt = fopen(nan_path, "r+b");
        f32 nan_value;

        if (corrupt == NULL) {
            remove(nan_path);
            return ML_STATUS_ERROR;
        }

        nan_value = (f32)NAN;
        /* Overwrite the first embedding float, right after the 20-byte header. */
        if (fseek(corrupt, 20, SEEK_SET) != 0 || fwrite(&nan_value, sizeof(nan_value), 1, corrupt) != 1) {
            fclose(corrupt);
            remove(nan_path);
            return ML_STATUS_ERROR;
        }
        fclose(corrupt);
    }

    if (ml_model_load_checkpoint(&model, nan_path) == ML_STATUS_OK) {
        ml_model_free(&model);
        remove(nan_path);
        return ML_STATUS_ERROR;
    }
    remove(nan_path);

    /* A fixed-layout checkpoint must end exactly after b2. */
    if (seeded_rng(&rng, 503u) != ML_STATUS_OK ||
        ml_model_init(&original, 2, 3, 4, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    if (ml_model_save_checkpoint(&original, trailing_path) != ML_STATUS_OK) {
        ml_model_free(&original);
        return ML_STATUS_ERROR;
    }
    ml_model_free(&original);

    file = fopen(trailing_path, "ab");
    if (file == NULL) {
        remove(trailing_path);
        return ML_STATUS_ERROR;
    }
    if (fputc(0xA5, file) == EOF) {
        fclose(file);
        remove(trailing_path);
        return ML_STATUS_ERROR;
    }
    if (fclose(file) != 0) {
        remove(trailing_path);
        return ML_STATUS_ERROR;
    }

    if (ml_model_load_checkpoint(&model, trailing_path) == ML_STATUS_OK) {
        ml_model_free(&model);
        remove(trailing_path);
        return ML_STATUS_ERROR;
    }
    remove(trailing_path);

    return ML_STATUS_OK;
}

static ml_status model_test_checkpoint_save_rejects_bad_args(void) {
    const char* nonfinite_path = "ml_model_test_ckpt_nonfinite.bin";
    const char* nonfinite_temp_path = "ml_model_test_ckpt_nonfinite.bin.tmp";
    ml_model invalid_model;
    ml_model valid_model;
    ml_rng rng;

    ml_model_set_empty(&invalid_model);

    if (seeded_rng(&rng, 503u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&valid_model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&invalid_model, "ml_model_test_ckpt_unused.bin") == ML_STATUS_OK) {
        ml_model_free(&valid_model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&valid_model, NULL) == ML_STATUS_OK) {
        ml_model_free(&valid_model);
        return ML_STATUS_ERROR;
    }

    remove(nonfinite_path);
    remove(nonfinite_temp_path);
    valid_model.embedding.data[0] = NAN;
    if (ml_model_save_checkpoint(&valid_model, nonfinite_path) != ML_STATUS_INVALID_STATE) {
        ml_model_free(&valid_model);
        remove(nonfinite_path);
        remove(nonfinite_temp_path);
        return ML_STATUS_ERROR;
    }
    {
        FILE* destination = fopen(nonfinite_path, "rb");
        FILE* temporary = fopen(nonfinite_temp_path, "rb");

        if (destination != NULL || temporary != NULL) {
            if (destination != NULL) fclose(destination);
            if (temporary != NULL) fclose(temporary);
            ml_model_free(&valid_model);
            remove(nonfinite_path);
            remove(nonfinite_temp_path);
            return ML_STATUS_ERROR;
        }
    }

    ml_model_free(&valid_model);
    return ML_STATUS_OK;
}

static ml_status model_test_adam_state_alloc_free_contract(void) {
    ml_model model;
    ml_adam_state adam;
    ml_rng rng;

    if (seeded_rng(&rng, 601u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 3, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_adam_state_alloc(&adam, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (!ml_adam_state_is_valid(&adam, &model)) {
        ml_model_free(&model);
        ml_adam_state_free(&adam);
        return ML_STATUS_ERROR;
    }

    /* Freshly allocated m/v buffers must start at zero, step at 0. */
    if (!near_f32(adam.m_w1.data[0], 0.0f) || !near_f32(adam.v_w1.data[0], 0.0f) ||
        !near_f32(adam.m_b1[0], 0.0f) || !near_f32(adam.v_b1[0], 0.0f) ||
        !near_f32(adam.m_w2.data[0], 0.0f) || !near_f32(adam.v_w2.data[0], 0.0f) ||
        !near_f32(adam.m_b2[0], 0.0f) || !near_f32(adam.v_b2[0], 0.0f) ||
        !near_f32(adam.m_embedding.data[0], 0.0f) || !near_f32(adam.v_embedding.data[0], 0.0f) ||
        adam.step != 0) {
        ml_model_free(&model);
        ml_adam_state_free(&adam);
        return ML_STATUS_ERROR;
    }

    ml_adam_state_free(&adam);
    ml_adam_state_free(&adam); /* idempotent double-free */

    if (ml_adam_state_is_valid(&adam, &model) || adam.step != 0) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    return ML_STATUS_OK;
}

static ml_status model_test_adam_state_alloc_rejects_bad_args(void) {
    ml_model model;
    ml_adam_state adam;
    ml_rng rng;

    if (seeded_rng(&rng, 602u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 3, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_adam_state_alloc(&adam, NULL) != ML_STATUS_INVALID_ARGUMENT ||
        !adam_is_empty_for_test(&adam)) {
        ml_model_free(&model);
        ml_adam_state_free(&adam);
        return ML_STATUS_ERROR;
    }

    if (ml_adam_state_alloc(NULL, &model) == ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    return ML_STATUS_OK;
}

static ml_status model_test_adam_state_alloc_rejects_model_alias(void) {
    union {
        ml_model model;
        ml_adam_state adam;
    } alias;
    ml_rng rng;
    f32* embedding_before;
    f32* w1_before;
    f32* b1_before;
    f32* w2_before;
    f32* b2_before;

    if (seeded_rng(&rng, 605u) != ML_STATUS_OK ||
        ml_model_init(&alias.model, 2, 2, 3, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    embedding_before = alias.model.embedding.data;
    w1_before = alias.model.w1.data;
    b1_before = alias.model.b1;
    w2_before = alias.model.w2.data;
    b2_before = alias.model.b2;

    if (ml_adam_state_alloc(&alias.adam, &alias.model) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !ml_model_is_valid(&alias.model) ||
        alias.model.embedding.data != embedding_before ||
        alias.model.w1.data != w1_before || alias.model.b1 != b1_before ||
        alias.model.w2.data != w2_before || alias.model.b2 != b2_before) {
        /* A corrupted model cannot be safely freed; report the preservation
         * failure without attempting to release it. */
        return ML_STATUS_ERROR;
    }

    ml_model_free(&alias.model);
    return ML_STATUS_OK;
}

static ml_status model_test_adam_state_is_valid_rejects_shape_mismatch(void) {
    ml_model model;
    ml_model other_model;
    ml_adam_state adam;
    ml_rng rng;
    ml_rng other_rng;

    if (seeded_rng(&rng, 603u) != ML_STATUS_OK || seeded_rng(&other_rng, 604u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 3, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    /* Different ctx only (same d_embed, same h_dim): this changes only
     * w1's row count (ctx*d_embed), leaving embedding/w2/b1/b2 shapes
     * identical -- isolates the w1-specific shape check from the other
     * (redundant) checks in ml_adam_state_is_valid, rather than
     * accidentally tripping a different, unrelated check instead. */
    if (ml_model_init(&other_model, 5, 2, 3, &other_rng) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_adam_state_alloc(&adam, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        return ML_STATUS_ERROR;
    }

    if (ml_adam_state_is_valid(&adam, &other_model)) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_adam_state_free(&adam);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    ml_model_free(&other_model);
    ml_adam_state_free(&adam);
    return ML_STATUS_OK;
}

static ml_status model_test_apply_gradients_adam_known_answer(void) {
    ml_model model;
    ml_model_gradients grad;
    ml_adam_state adam;
    ml_rng rng;

    if (seeded_rng(&rng, 701u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_adam_state_alloc(&adam, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    /*
     * Hand-computed single Adam step on one scalar entry:
     *   param = 1.0, grad = 0.5, m0 = v0 = 0 (fresh state)
     *   beta1 = 0.9, beta2 = 0.999, eps = 1e-8, lr = 0.1
     *
     *   m1 = 0.9*0 + 0.1*0.5   = 0.05
     *   v1 = 0.999*0 + 0.001*0.25 = 0.00025
     *   step = 1
     *   m_hat = m1 / (1 - 0.9^1)   = 0.05 / 0.1  = 0.5
     *   v_hat = v1 / (1 - 0.999^1) = 0.00025/0.001 = 0.25
     *   update = lr * m_hat / (sqrt(v_hat) + eps)
     *          = 0.1 * 0.5 / (0.5 + 1e-8) ~= 0.0999999984
     *   param1 = 1.0 - update ~= 0.9000000016
     *
     * (On the very first step from zero-initialized moments, Adam's bias
     * correction makes m_hat == grad and v_hat == grad^2 exactly, so the
     * update collapses to lr * sign(grad) -- a known Adam property, not a
     * coincidence, which is exactly why this is a clean hand-checkable case.)
     */
    model.w1.data[0] = 1.0f;
    grad.d_w1.data[0] = 0.5f;

    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 0.999f, 1e-8f) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        ml_adam_state_free(&adam);
        return ML_STATUS_ERROR;
    }

    if (!near_f32(model.w1.data[0], 0.9f)) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        ml_adam_state_free(&adam);
        return ML_STATUS_ERROR;
    }

    if (adam.step != 1) {
        ml_model_free(&model);
        ml_model_gradients_free(&grad);
        ml_adam_state_free(&adam);
        return ML_STATUS_ERROR;
    }

    ml_model_free(&model);
    ml_model_gradients_free(&grad);
    ml_adam_state_free(&adam);
    return ML_STATUS_OK;
}

static ml_status model_test_apply_gradients_adam_rejects_bad_args(void) {
    ml_model model;
    ml_model other_model;
    ml_model_gradients grad;
    ml_adam_state adam;
    ml_rng rng;
    ml_rng other_rng;
    f32 original_param;
    f32* original_adam_m_w2;

    if (seeded_rng(&rng, 702u) != ML_STATUS_OK || seeded_rng(&other_rng, 703u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 2, 2, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&other_model, 5, 2, 2, &other_rng) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        return ML_STATUS_ERROR;
    }

    if (ml_adam_state_alloc(&adam, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_free(&other_model);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    /* lr <= 0. */
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.0f, 0.9f, 0.999f, 1e-8f) == ML_STATUS_OK) {
        goto fail;
    }
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, INFINITY, 0.9f, 0.999f, 1e-8f) == ML_STATUS_OK ||
        ml_model_apply_gradients_adam(&model, &grad, &adam, NAN, 0.9f, 0.999f, 1e-8f) == ML_STATUS_OK) {
        goto fail;
    }

    /* beta1 out of (0,1). */
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 1.0f, 0.999f, 1e-8f) == ML_STATUS_OK) {
        goto fail;
    }
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.0f, 0.999f, 1e-8f) == ML_STATUS_OK) {
        goto fail;
    }

    /* beta2 out of (0,1). */
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 1.0f, 1e-8f) == ML_STATUS_OK) {
        goto fail;
    }

    /* eps <= 0. */
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 0.999f, 0.0f) == ML_STATUS_OK) {
        goto fail;
    }
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 0.999f, INFINITY) == ML_STATUS_OK ||
        ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 0.999f, NAN) == ML_STATUS_OK) {
        goto fail;
    }

    adam.step = -1;
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 0.999f, 1e-8f) == ML_STATUS_OK ||
        adam.step != -1) {
        goto fail;
    }

    adam.step = LONG_MAX;
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 0.999f, 1e-8f) == ML_STATUS_OK ||
        adam.step != LONG_MAX) {
        goto fail;
    }
    adam.step = 0;

    original_param = model.embedding.data[0];
    grad.d_embedding.data[0] = NAN;
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 0.999f, 1e-8f) !=
            ML_STATUS_INVALID_STATE ||
        adam.step != 0 || !near_f32(model.embedding.data[0], original_param)) {
        goto fail;
    }
    grad.d_embedding.data[0] = 0.0f;

    adam.m_embedding.data[0] = INFINITY;
    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.1f, 0.9f, 0.999f, 1e-8f) !=
            ML_STATUS_INVALID_STATE ||
        adam.step != 0 || !near_f32(model.embedding.data[0], original_param)) {
        goto fail;
    }
    adam.m_embedding.data[0] = 0.0f;

    grad.d_w2.data[0] = FLT_MAX;
    if (ml_model_apply_gradients_adam(&model, &grad, &adam,
                                      0.1f, 0.9f, 0.999f, 1e-8f) !=
            ML_STATUS_INVALID_STATE ||
        adam.step != 0 || !near_f32(model.embedding.data[0], original_param) ||
        !near_f32(adam.m_embedding.data[0], 0.0f) ||
        !near_f32(adam.v_w2.data[0], 0.0f)) {
        goto fail;
    }
    grad.d_w2.data[0] = 0.0f;

    original_adam_m_w2 = adam.m_w2.data;
    adam.m_w2.data = model.embedding.data;
    if (ml_adam_state_is_valid(&adam, &model) ||
        ml_model_apply_gradients_adam(&model, &grad, &adam,
                                      0.1f, 0.9f, 0.999f, 1e-8f) !=
            ML_STATUS_INVALID_ARGUMENT ||
        adam.step != 0 || !near_f32(model.embedding.data[0], original_param)) {
        adam.m_w2.data = original_adam_m_w2;
        goto fail;
    }
    adam.m_w2.data = original_adam_m_w2;

    /* adam allocated against a differently-shaped model. */
    if (ml_model_apply_gradients_adam(&other_model, &grad, &adam, 0.1f, 0.9f, 0.999f, 1e-8f) == ML_STATUS_OK) {
        goto fail;
    }

    ml_model_free(&model);
    ml_model_free(&other_model);
    ml_model_gradients_free(&grad);
    ml_adam_state_free(&adam);
    return ML_STATUS_OK;

fail:
    ml_model_free(&model);
    ml_model_free(&other_model);
    ml_model_gradients_free(&grad);
    ml_adam_state_free(&adam);
    return ML_STATUS_ERROR;
}

static ml_status model_test_one_adam_step_reduces_loss(void) {
    ml_model model;
    ml_model_activations act;
    ml_model_gradients grad;
    ml_adam_state adam;
    ml_rng rng;
    uint8_t context[4];
    uint8_t targets[2];
    f32 loss_before;
    f32 loss_after;

    if (seeded_rng(&rng, 704u) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_init(&model, 2, 3, 4, &rng) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    context[0] = 3;  context[1] = 7;
    context[2] = 12; context[3] = 3;
    targets[0] = 20;
    targets[1] = 40;

    if (ml_model_activations_alloc(&act, &model, 2) != ML_STATUS_OK) {
        ml_model_free(&model);
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&grad, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        return ML_STATUS_ERROR;
    }

    if (ml_adam_state_alloc(&adam, &model) != ML_STATUS_OK) {
        ml_model_free(&model);
        ml_model_activations_free(&act);
        ml_model_gradients_free(&grad);
        return ML_STATUS_ERROR;
    }

    if (ml_model_forward(&model, context, &act) != ML_STATUS_OK) {
        goto fail;
    }

    if (ml_model_backward(&model, &act, context, targets, &grad, &loss_before) != ML_STATUS_OK) {
        goto fail;
    }

    if (ml_model_apply_gradients_adam(&model, &grad, &adam, 0.01f, 0.9f, 0.999f, 1e-8f) != ML_STATUS_OK) {
        goto fail;
    }

    if (compute_loss_only(&model, context, targets, 2, &loss_after) != ML_STATUS_OK) {
        goto fail;
    }

    if (!(loss_after < loss_before)) {
        goto fail;
    }

    ml_model_free(&model);
    ml_model_activations_free(&act);
    ml_model_gradients_free(&grad);
    ml_adam_state_free(&adam);
    return ML_STATUS_OK;

fail:
    ml_model_free(&model);
    ml_model_activations_free(&act);
    ml_model_gradients_free(&grad);
    ml_adam_state_free(&adam);
    return ML_STATUS_ERROR;
}

static ml_status model_test_checkpoint_v2_integrity(void) {
    const char* path = "ml_model_test_v2_integrity.bin";
    ml_model model, destination;
    ml_rng rng;
    ml_status status = ML_STATUS_ERROR;
    FILE* file = NULL;
    f32* original_pointer;
    int byte;
    uint32_t huge_header[5] = {ML_CKPT_MAGIC, ML_CKPT_VERSION, 2147483647u, 1u, 2147483647u};
    ml_model_set_empty(&model); ml_model_set_empty(&destination);
    ml_rng_seed(&rng, 42u);
    if ((ml_checkpoint_crc32(UINT32_MAX, "123456789", 9) ^ UINT32_MAX) != 0xCBF43926u) goto cleanup;
    if (ml_model_init(&model, 1, 1, 1, &rng) != ML_STATUS_OK ||
        ml_model_save_checkpoint(&model, path) != ML_STATUS_OK ||
        ml_model_load_checkpoint(&destination, path) != ML_STATUS_OK) goto cleanup;
    original_pointer = destination.embedding.data;
    file = fopen(path, "r+b");
    if (file == NULL || fseek(file, 20, SEEK_SET) != 0 || (byte = fgetc(file)) == EOF ||
        fseek(file, 20, SEEK_SET) != 0 || fputc(byte ^ 1, file) == EOF) goto cleanup;
    if (fclose(file) != 0) { file = NULL; goto cleanup; }
    file = NULL;
    /* A least-significant mantissa bit leaves the float finite. CRC must reject it. */
    if (ml_model_load_checkpoint(&destination, path) == ML_STATUS_OK ||
        destination.embedding.data != original_pointer || models_have_identical_params(&model, &destination) != ML_STATUS_OK) goto cleanup;
    file = fopen(path, "wb");
    if (file == NULL || fwrite(huge_header, sizeof(huge_header), 1, file) != 1) goto cleanup;
    if (fclose(file) != 0) { file = NULL; goto cleanup; }
    file = NULL;
    if (ml_model_load_checkpoint(&destination, path) == ML_STATUS_OK || destination.embedding.data != original_pointer) goto cleanup;
    status = ML_STATUS_OK;
cleanup:
    if (file != NULL) fclose(file);
    ml_model_free(&model); ml_model_free(&destination);
    remove(path);
    return status;
}

ml_status ml_run_model_tests(void) {
    if (model_test_checkpoint_v2_integrity() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model v2 checksum and allocation bounds", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    ml_print_separator();
    printf("Running ml_model tests...\n");
    ml_print_separator();

    if (model_test_init_free_happy_path() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model init-free-happy-path", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_free_is_idempotent() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model free-is-idempotent", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_rejects_invalid_dims() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model rejects-invalid-dims", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_rejects_null_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model rejects-null-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_init_rejects_rng_alias() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model init-rejects-rng-alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_deterministic_given_same_seed() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model deterministic-given-same-seed", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_forward_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model forward-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_forward_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model forward-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_forward_failure_is_transactional() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model forward-failure-is-transactional", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_activations_alloc_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model activations-alloc-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_activations_alloc_rejects_model_alias() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model activations-alloc-rejects-model-alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_gradients_alloc_free_contract() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model gradients-alloc-free-contract", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_gradients_alloc_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model gradients-alloc-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_gradients_alloc_rejects_model_alias() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model gradients-alloc-rejects-model-alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_backward_numerical_gradient_check() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model backward-numerical-gradient-check", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_backward_failure_is_transactional() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model backward-failure-is-transactional", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_apply_gradients_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model apply-gradients-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_apply_gradients_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model apply-gradients-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_one_sgd_step_reduces_loss() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model one-sgd-step-reduces-loss", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_checkpoint_round_trip() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model checkpoint-round-trip", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_checkpoint_replaces_existing_via_temp_file() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model checkpoint-replaces-existing-via-temp-file", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_checkpoint_preserves_other_staging_files() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model checkpoint preserves other staging files", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
#ifdef _WIN32
    if (model_test_checkpoint_concurrent_writers() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model concurrent checkpoint writers", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
#endif

    if (model_test_checkpoint_load_is_transactional() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model checkpoint-load-is-transactional", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_checkpoint_rejects_bad_files() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model checkpoint-rejects-bad-files", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_checkpoint_save_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model checkpoint-save-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_adam_state_alloc_free_contract() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model adam-state-alloc-free-contract", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_adam_state_alloc_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model adam-state-alloc-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_adam_state_alloc_rejects_model_alias() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model adam-state-alloc-rejects-model-alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_adam_state_is_valid_rejects_shape_mismatch() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model adam-state-is-valid-rejects-shape-mismatch", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_apply_gradients_adam_known_answer() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model apply-gradients-adam-known-answer", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_apply_gradients_adam_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model apply-gradients-adam-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (model_test_one_adam_step_reduces_loss() != ML_STATUS_OK) {
        ml_print_test_summary("ml_model one-adam-step-reduces-loss", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("ml_model tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
