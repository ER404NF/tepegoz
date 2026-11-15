#include "ml_train_test.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "ml_console.h"
#include "ml_train.h"

static int near_f32(f32 a, f32 b) {
    return fabs((double)a - (double)b) < 1e-5;
}

static int train_context_is_empty_for_test(const ml_train_context* tc) {
    return tc != NULL &&
           tc->dataset.tokens == NULL && tc->dataset.n == 0u &&
           tc->dataset.train_n == 0u && tc->dataset.val_n == 0u &&
           tc->dataset.test_n == 0u &&
           tc->train_rng.state == 0u && tc->train_rng.initial_seed == 0u && tc->train_rng.is_seeded == 0 &&
           tc->eval_rng.state == 0u && tc->eval_rng.initial_seed == 0u && tc->eval_rng.is_seeded == 0 &&
           tc->model.ctx == 0 && tc->model.d_embed == 0 && tc->model.h_dim == 0 &&
           tc->model.embedding.data == NULL && tc->model.w1.data == NULL &&
           tc->model.b1 == NULL && tc->model.w2.data == NULL && tc->model.b2 == NULL &&
           tc->adam.m_embedding.data == NULL && tc->adam.v_embedding.data == NULL &&
           tc->adam.m_w1.data == NULL && tc->adam.v_w1.data == NULL &&
           tc->adam.m_b1 == NULL && tc->adam.v_b1 == NULL &&
           tc->adam.m_w2.data == NULL && tc->adam.v_w2.data == NULL &&
           tc->adam.m_b2 == NULL && tc->adam.v_b2 == NULL && tc->adam.step == 0;
}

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

static ml_status models_are_byte_identical(const ml_model* a, const ml_model* b) {
    size_t embedding_bytes;
    size_t w1_bytes;
    size_t b1_bytes;
    size_t w2_bytes;
    size_t b2_bytes;

    if (!ml_model_is_valid(a) || !ml_model_is_valid(b) ||
        a->ctx != b->ctx || a->d_embed != b->d_embed || a->h_dim != b->h_dim) {
        return ML_STATUS_ERROR;
    }

    embedding_bytes = (size_t)a->embedding.rows * (size_t)a->embedding.cols * sizeof(f32);
    w1_bytes = (size_t)a->w1.rows * (size_t)a->w1.cols * sizeof(f32);
    b1_bytes = (size_t)a->h_dim * sizeof(f32);
    w2_bytes = (size_t)a->w2.rows * (size_t)a->w2.cols * sizeof(f32);
    b2_bytes = (size_t)ML_MODEL_VOCAB_SIZE * sizeof(f32);

    if (memcmp(a->embedding.data, b->embedding.data, embedding_bytes) != 0 ||
        memcmp(a->w1.data, b->w1.data, w1_bytes) != 0 ||
        memcmp(a->b1, b->b1, b1_bytes) != 0 ||
        memcmp(a->w2.data, b->w2.data, w2_bytes) != 0 ||
        memcmp(a->b2, b->b2, b2_bytes) != 0) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status compute_eval_loss(const ml_model* model,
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

static void make_default_cfg(ml_cli_config* cfg, const char* data_path) {
    ml_cli_config_set_defaults(cfg);
    cfg->mode = ML_CLI_MODE_TRAIN;
    cfg->data_path = data_path;
    cfg->ctx = 4;
    cfg->d_embed = 8;
    cfg->h_dim = 16;
    cfg->seed = 42ULL;
}

static ml_status train_test_setup_happy_path(void) {
    const char* path = "ml_train_test_data.txt";
    const unsigned char data[100] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc;

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (tc.dataset.n != sizeof(data) || tc.dataset.train_n + tc.dataset.val_n != tc.dataset.n) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (!ml_model_is_valid(&tc.model) ||
        tc.model.ctx != cfg.ctx || tc.model.d_embed != cfg.d_embed || tc.model.h_dim != cfg.h_dim) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);

    if (ml_model_is_valid(&tc.model)) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_setup_deterministic_given_same_seed(void) {
    const char* path = "ml_train_test_determinism.txt";
    const unsigned char data[50] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc_a;
    ml_train_context tc_b;
    int i;
    int count;

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);

    if (ml_train_setup(&tc_a, &cfg) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_setup(&tc_b, &cfg) != ML_STATUS_OK) {
        ml_train_context_free(&tc_a);
        remove(path);
        return ML_STATUS_ERROR;
    }

    count = tc_a.model.embedding.rows * tc_a.model.embedding.cols;
    for (i = 0; i < count; ++i) {
        if (!near_f32(tc_a.model.embedding.data[i], tc_b.model.embedding.data[i])) {
            ml_train_context_free(&tc_a);
            ml_train_context_free(&tc_b);
            remove(path);
            return ML_STATUS_ERROR;
        }
    }

    ml_train_context_free(&tc_a);
    ml_train_context_free(&tc_b);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_setup_rejects_bad_args(void) {
    const char* path = "ml_train_test_bad_args.txt";
    const unsigned char data[10] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc;

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    /* NULL tc / cfg. */
    make_default_cfg(&cfg, path);
    if (ml_train_setup(NULL, &cfg) == ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    memset(&tc, 0xA5, sizeof(tc));
    if (ml_train_setup(&tc, NULL) != ML_STATUS_INVALID_ARGUMENT ||
        !train_context_is_empty_for_test(&tc)) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* NULL data_path. */
    make_default_cfg(&cfg, NULL);
    if (ml_train_setup(&tc, &cfg) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* Invalid ctx/d_embed/h_dim. */
    make_default_cfg(&cfg, path);
    cfg.ctx = 0;
    if (ml_train_setup(&tc, &cfg) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);
    cfg.d_embed = -1;
    if (ml_train_setup(&tc, &cfg) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);
    cfg.h_dim = 0;
    if (ml_train_setup(&tc, &cfg) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);
    cfg.optimizer = (ml_cli_optimizer)99;
    if (ml_train_setup(&tc, &cfg) != ML_STATUS_INVALID_ARGUMENT ||
        !train_context_is_empty_for_test(&tc)) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* Nonexistent data file. */
    make_default_cfg(&cfg, "ml_train_test_does_not_exist.txt");
    if (ml_train_setup(&tc, &cfg) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_setup_rejects_config_alias(void) {
    union {
        ml_train_context tc;
        ml_cli_config cfg;
    } alias;
    ml_cli_config before;

    make_default_cfg(&alias.cfg, "ml_train_alias_data.txt");
    before = alias.cfg;

    if (ml_train_setup(&alias.tc, &alias.cfg) != ML_STATUS_INVALID_ARGUMENT ||
        alias.cfg.mode != before.mode ||
        alias.cfg.data_path != before.data_path ||
        alias.cfg.ckpt_path != before.ckpt_path ||
        alias.cfg.prompt != before.prompt || alias.cfg.seed != before.seed ||
        alias.cfg.steps != before.steps || alias.cfg.batch != before.batch ||
        alias.cfg.ctx != before.ctx || alias.cfg.d_embed != before.d_embed ||
        alias.cfg.h_dim != before.h_dim || alias.cfg.lr != before.lr ||
        alias.cfg.eval_every != before.eval_every ||
        alias.cfg.save_every != before.save_every ||
        alias.cfg.temp != before.temp || alias.cfg.topk != before.topk ||
        alias.cfg.optimizer != before.optimizer ||
        alias.cfg.beta1 != before.beta1 || alias.cfg.beta2 != before.beta2 ||
        alias.cfg.eps != before.eps) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status train_test_run_reduces_loss(void) {
    const char* path = "ml_train_test_run_data.txt";
    unsigned char data[300];
    ml_cli_config cfg;
    ml_train_context tc;
    uint8_t eval_context[4];
    uint8_t eval_target[1];
    f32 loss_before;
    f32 loss_after;
    f32 last_step_loss;
    int i;

    /* Repeating "abcd" pattern: real learnable structure, unlike random
     * bytes, so a training loop that's actually wired correctly should
     * measurably reduce loss on it. */
    for (i = 0; i < (int)sizeof(data); ++i) {
        data[i] = (unsigned char)('a' + (i % 4));
    }

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);
    cfg.ctx = 4;
    cfg.d_embed = 8;
    cfg.h_dim = 16;
    cfg.batch = 4;
    cfg.seed = 7ULL;
    cfg.lr = 0.2;
    cfg.steps = 200;

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* Fixed evaluation window, not sampled via RNG: "abcd" -> next 'a'. */
    eval_context[0] = 'a';
    eval_context[1] = 'b';
    eval_context[2] = 'c';
    eval_context[3] = 'd';
    eval_target[0] = 'a';

    if (compute_eval_loss(&tc.model, eval_context, eval_target, 1, &loss_before) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc, &cfg, &last_step_loss) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (compute_eval_loss(&tc.model, eval_context, eval_target, 1, &loss_after) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (!(loss_after < loss_before)) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_eval_cadence_does_not_change_training(void) {
    const char* path = "ml_train_test_eval_rng_isolation.txt";
    unsigned char data[300];
    ml_cli_config cfg_no_eval;
    ml_cli_config cfg_frequent_eval;
    ml_train_context tc_no_eval;
    ml_train_context tc_frequent_eval;
    f32 loss_no_eval;
    f32 loss_frequent_eval;
    int i;

    for (i = 0; i < (int)sizeof(data); ++i) {
        data[i] = (unsigned char)('a' + (i % 4));
    }

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg_no_eval, path);
    cfg_no_eval.batch = 4;
    cfg_no_eval.seed = 1234ULL;
    cfg_no_eval.lr = 0.05;
    cfg_no_eval.steps = 8;
    cfg_no_eval.eval_every = 1000000;

    cfg_frequent_eval = cfg_no_eval;
    cfg_frequent_eval.eval_every = 1;

    if (ml_train_setup(&tc_no_eval, &cfg_no_eval) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_setup(&tc_frequent_eval, &cfg_frequent_eval) != ML_STATUS_OK) {
        ml_train_context_free(&tc_no_eval);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc_no_eval, &cfg_no_eval, &loss_no_eval) != ML_STATUS_OK ||
        ml_train_run(&tc_frequent_eval, &cfg_frequent_eval, &loss_frequent_eval) != ML_STATUS_OK) {
        ml_train_context_free(&tc_no_eval);
        ml_train_context_free(&tc_frequent_eval);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* Evaluation may consume only eval_rng. Training batches and every
     * resulting parameter must remain byte-identical across cadences. */
    if (tc_no_eval.train_rng.state != tc_frequent_eval.train_rng.state ||
        tc_no_eval.eval_rng.state == tc_frequent_eval.eval_rng.state ||
        models_are_byte_identical(&tc_no_eval.model, &tc_frequent_eval.model) != ML_STATUS_OK) {
        ml_train_context_free(&tc_no_eval);
        ml_train_context_free(&tc_frequent_eval);
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc_no_eval);
    ml_train_context_free(&tc_frequent_eval);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_setup_leaves_adam_empty_for_sgd(void) {
    const char* path = "ml_train_test_sgd_no_adam_data.txt";
    const unsigned char data[300] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc;

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);
    /* cfg.optimizer defaults to ML_CLI_OPTIMIZER_SGD via
     * ml_cli_config_set_defaults inside make_default_cfg. */

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* No wasted allocation for the common SGD case. */
    if (ml_adam_state_is_valid(&tc.adam, &tc.model)) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_run_reduces_loss_with_adam(void) {
    const char* path = "ml_train_test_run_adam_data.txt";
    unsigned char data[300];
    ml_cli_config cfg;
    ml_train_context tc;
    uint8_t eval_context[4];
    uint8_t eval_target[1];
    f32 loss_before;
    f32 loss_after;
    f32 last_step_loss;
    int i;

    /* Same repeating "abcd" pattern as the SGD version of this test. */
    for (i = 0; i < (int)sizeof(data); ++i) {
        data[i] = (unsigned char)('a' + (i % 4));
    }

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);
    cfg.ctx = 4;
    cfg.d_embed = 8;
    cfg.h_dim = 16;
    cfg.batch = 4;
    cfg.seed = 7ULL;
    cfg.optimizer = ML_CLI_OPTIMIZER_ADAM;
    cfg.lr = 0.02; /* Adam's effective step size differs from SGD's; a
                    * smaller lr than the SGD test's 0.2 keeps this stable. */
    cfg.beta1 = 0.9;
    cfg.beta2 = 0.999;
    cfg.eps = 1e-8;
    cfg.steps = 200;

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* Adam state must actually be allocated this time. */
    if (!ml_adam_state_is_valid(&tc.adam, &tc.model)) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    eval_context[0] = 'a';
    eval_context[1] = 'b';
    eval_context[2] = 'c';
    eval_context[3] = 'd';
    eval_target[0] = 'a';

    if (compute_eval_loss(&tc.model, eval_context, eval_target, 1, &loss_before) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc, &cfg, &last_step_loss) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (compute_eval_loss(&tc.model, eval_context, eval_target, 1, &loss_after) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (!(loss_after < loss_before)) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* The Adam step counter must have advanced once per training step. */
    if (tc.adam.step != cfg.steps) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_run_rejects_bad_args(void) {
    const char* path = "ml_train_test_run_bad_args.txt";
    const unsigned char data[100] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc;
    ml_train_context unset_tc;
    f32 loss;

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);
    cfg.steps = 5;

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_set_empty(&unset_tc);

    /* NULL args. */
    if (ml_train_run(NULL, &cfg, &loss) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc, NULL, &loss) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc, &cfg, NULL) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* Never-setup (empty) train context: model is not valid. */
    if (ml_train_run(&unset_tc, &cfg, &loss) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* steps <= 0. */
    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.steps = 0;
        if (ml_train_run(&tc, &bad_cfg, &loss) == ML_STATUS_OK) {
            ml_train_context_free(&tc);
            remove(path);
            return ML_STATUS_ERROR;
        }
    }

    /* batch <= 0. */
    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.batch = 0;
        if (ml_train_run(&tc, &bad_cfg, &loss) == ML_STATUS_OK) {
            ml_train_context_free(&tc);
            remove(path);
            return ML_STATUS_ERROR;
        }
    }

    /* ctx mismatched against the already-built model. */
    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.ctx = cfg.ctx + 1;
        if (ml_train_run(&tc, &bad_cfg, &loss) == ML_STATUS_OK) {
            ml_train_context_free(&tc);
            remove(path);
            return ML_STATUS_ERROR;
        }
    }

    /* Unknown optimizer must not silently fall back to SGD. */
    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.optimizer = (ml_cli_optimizer)99;
        if (ml_train_run(&tc, &bad_cfg, &loss) != ML_STATUS_INVALID_ARGUMENT) {
            ml_train_context_free(&tc);
            remove(path);
            return ML_STATUS_ERROR;
        }
    }

    ml_train_context_free(&tc);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_eval_loss_reflects_validation_split(void) {
    const char* path = "ml_train_test_eval_split.txt";
    unsigned char data[1000];
    ml_cli_config cfg;
    ml_train_context tc;
    f32 last_train_loss;
    f32 val_loss;
    int i;

    /*
     * First 900 bytes: constant 'a' (train split, via the fixed 0.9
     * fraction). Last 100 bytes: constant 'b' (validation split).
     * A model that has genuinely learned only the train pattern should
     * perform distinctly worse on the val pattern -- if the wiring
     * accidentally sampled from train instead of val, loss would look
     * anomalously low instead.
     */
    for (i = 0; i < 900; ++i) {
        data[i] = (unsigned char)'a';
    }
    for (i = 900; i < 1000; ++i) {
        data[i] = (unsigned char)'b';
    }

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);
    cfg.ctx = 4;
    cfg.d_embed = 8;
    cfg.h_dim = 16;
    cfg.batch = 4;
    cfg.seed = 11ULL;
    cfg.lr = 0.2;
    cfg.steps = 150;
    cfg.eval_every = 1000000; /* disable in-loop reporting for this test */

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc, &cfg, &last_train_loss) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_eval_loss(&tc, &cfg, &val_loss) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    /* Genuine validation loss (on the never-trained-on 'b' pattern) must
     * be clearly worse than the final training loss (on the well-learned
     * 'a' pattern). */
    if (!(val_loss > last_train_loss)) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_eval_loss_rejects_bad_args(void) {
    const char* path = "ml_train_test_eval_bad_args.txt";
    const unsigned char data[100] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc;
    ml_train_context unset_tc;
    f32 val_loss;

    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    make_default_cfg(&cfg, path);

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_set_empty(&unset_tc);

    if (ml_train_eval_loss(NULL, &cfg, &val_loss) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_eval_loss(&tc, NULL, &val_loss) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_eval_loss(&tc, &cfg, NULL) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_eval_loss(&unset_tc, &cfg, &val_loss) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(path);
        return ML_STATUS_ERROR;
    }

    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.batch = 0;
        if (ml_train_eval_loss(&tc, &bad_cfg, &val_loss) == ML_STATUS_OK) {
            ml_train_context_free(&tc);
            remove(path);
            return ML_STATUS_ERROR;
        }
    }

    {
        ml_cli_config bad_cfg = cfg;

        bad_cfg.ctx = cfg.ctx + 1;
        if (ml_train_eval_loss(&tc, &bad_cfg, &val_loss) == ML_STATUS_OK) {
            ml_train_context_free(&tc);
            remove(path);
            return ML_STATUS_ERROR;
        }
    }

    ml_train_context_free(&tc);
    remove(path);
    return ML_STATUS_OK;
}

static ml_status train_test_run_saves_checkpoint_periodically(void) {
    const char* data_path = "ml_train_test_ckpt_data.txt";
    const char* ckpt_path = "ml_train_test_ckpt_output.bin";
    const unsigned char data[200] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc;
    ml_model loaded;
    f32 final_loss;

    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    remove(ckpt_path);

    make_default_cfg(&cfg, data_path);
    cfg.ckpt_path = ckpt_path;
    cfg.steps = 20;
    cfg.save_every = 5;
    cfg.eval_every = 1000000; /* not the focus of this test */

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc, &cfg, &final_loss) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    /* 20 steps at save_every=5 means the last save is exactly at step 20,
     * i.e. after training finished -- so the checkpoint on disk should
     * match the final in-memory model exactly. */
    ml_model_set_empty(&loaded);
    if (ml_model_load_checkpoint(&loaded, ckpt_path) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    if (models_have_identical_params(&tc.model, &loaded) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        ml_model_free(&loaded);
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);
    ml_model_free(&loaded);
    remove(data_path);
    remove(ckpt_path);
    return ML_STATUS_OK;
}

static ml_status train_test_setup_resumes_from_existing_checkpoint(void) {
    const char* data_path = "ml_train_test_resume_data.txt";
    const char* ckpt_path = "ml_train_test_resume_ckpt.bin";
    const unsigned char data[300] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc_first;
    ml_train_context tc_resumed;
    f32 loss;

    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    remove(ckpt_path);

    make_default_cfg(&cfg, data_path);
    cfg.ckpt_path = ckpt_path;
    cfg.steps = 50;
    cfg.lr = 0.1;

    /* First run: no checkpoint exists yet, so this must fresh-init and
     * then save a checkpoint after training a bit. */
    if (ml_train_setup(&tc_first, &cfg) != ML_STATUS_OK) {
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    if (ml_train_run(&tc_first, &cfg, &loss) != ML_STATUS_OK) {
        ml_train_context_free(&tc_first);
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&tc_first.model, ckpt_path) != ML_STATUS_OK) {
        ml_train_context_free(&tc_first);
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    /* Second setup call, same cfg, checkpoint now exists at ckpt_path:
     * must resume (load those exact trained params), not fresh-init
     * (which would produce different random params almost certainly). */
    if (ml_train_setup(&tc_resumed, &cfg) != ML_STATUS_OK) {
        ml_train_context_free(&tc_first);
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    if (models_have_identical_params(&tc_first.model, &tc_resumed.model) != ML_STATUS_OK) {
        ml_train_context_free(&tc_first);
        ml_train_context_free(&tc_resumed);
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc_first);
    ml_train_context_free(&tc_resumed);
    remove(data_path);
    remove(ckpt_path);
    return ML_STATUS_OK;
}

static ml_status train_test_setup_rejects_shape_mismatch_on_resume(void) {
    const char* data_path = "ml_train_test_resume_mismatch_data.txt";
    const char* ckpt_path = "ml_train_test_resume_mismatch_ckpt.bin";
    const unsigned char data[300] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc;

    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    remove(ckpt_path);

    make_default_cfg(&cfg, data_path);
    cfg.ckpt_path = ckpt_path;

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    if (ml_model_save_checkpoint(&tc.model, ckpt_path) != ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);

    /* Same ckpt_path, but a different h_dim than what was saved: must be
     * rejected, not silently resolved by preferring either side. */
    cfg.h_dim = cfg.h_dim + 1;

    if (ml_train_setup(&tc, &cfg) == ML_STATUS_OK) {
        ml_train_context_free(&tc);
        remove(data_path);
        remove(ckpt_path);
        return ML_STATUS_ERROR;
    }

    remove(data_path);
    remove(ckpt_path);
    return ML_STATUS_OK;
}

static ml_status train_test_setup_fresh_inits_when_no_checkpoint_yet(void) {
    const char* data_path = "ml_train_test_no_ckpt_yet_data.txt";
    const char* ckpt_path = "ml_train_test_no_ckpt_yet.bin";
    const unsigned char data[300] = { 0 };
    ml_cli_config cfg;
    ml_train_context tc;

    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    remove(ckpt_path); /* make sure it genuinely does not exist */

    make_default_cfg(&cfg, data_path);
    cfg.ckpt_path = ckpt_path;

    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    if (!ml_model_is_valid(&tc.model)) {
        ml_train_context_free(&tc);
        remove(data_path);
        return ML_STATUS_ERROR;
    }

    ml_train_context_free(&tc);
    remove(data_path);
    return ML_STATUS_OK;
}

static ml_status train_test_output_overlap(void) {
    const char* path = "ml_train_test_output_overlap.txt";
    const unsigned char data[300] = {0};
    ml_cli_config cfg;
    ml_train_context tc;
    ml_train_context before;
    ml_status status = ML_STATUS_ERROR;
    f32* outputs[6];
    size_t i;
    ml_train_context_set_empty(&tc);
    if (write_test_file(path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    make_default_cfg(&cfg, path);
    cfg.optimizer = ML_CLI_OPTIMIZER_ADAM;
    cfg.steps = 1;
    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        goto cleanup;
    }
    memcpy(&before, &tc, sizeof(tc));
    outputs[0] = tc.model.b2;
    outputs[1] = tc.model.embedding.data;
    outputs[2] = tc.adam.m_w1.data;
    outputs[3] = (f32*)tc.dataset.tokens;
    outputs[4] = (f32*)&tc.train_rng.state;
    outputs[5] = (f32*)&cfg.lr;
    for (i = 0; i < 6u; ++i) {
        unsigned char original[sizeof(f32)];
        memcpy(original, outputs[i], sizeof(original));
        if (ml_train_run(&tc, &cfg, outputs[i]) != ML_STATUS_INVALID_ARGUMENT ||
            ml_train_eval_loss(&tc, &cfg, outputs[i]) != ML_STATUS_INVALID_ARGUMENT ||
            memcmp(original, outputs[i], sizeof(original)) != 0 ||
            memcmp(&before, &tc, sizeof(tc)) != 0) {
            goto cleanup;
        }
    }
    status = ML_STATUS_OK;
cleanup:
    ml_train_context_free(&tc);
    remove(path);
    return status;
}

static ml_status train_test_numeric_validation_and_save_reporting(void) {
    const char* data_path = "ml_train_test_reporting.txt";
    const char* save_path = "ml_train_test_reporting.bin";
    const unsigned char data[300] = {0};
    ml_cli_config cfg;
    ml_train_context tc;
    ml_train_context before;
    ml_status status = ML_STATUS_ERROR;
    f32 loss = -1.0f;
    int i;
    ml_train_context_set_empty(&tc);
    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    make_default_cfg(&cfg, data_path);
    cfg.optimizer = ML_CLI_OPTIMIZER_ADAM;
    cfg.steps = 1;
    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) {
        goto cleanup;
    }
    memcpy(&before, &tc, sizeof(tc));
    for (i = 0; i < 6; ++i) {
        ml_cli_config bad = cfg;
        ml_train_context rejected;
        switch (i) {
            case 0: bad.lr = 1e300; break;
            case 1: bad.lr = 1e-300; break;
            case 2: bad.beta1 = 0.999999999; break;
            case 3: bad.beta2 = 0.999999999; break;
            case 4: bad.eps = 1e300; break;
            default: bad.eps = 1e-300; break;
        }
        if (ml_train_run(&tc, &bad, &loss) != ML_STATUS_INVALID_ARGUMENT ||
            loss != -1.0f || memcmp(&before, &tc, sizeof(tc)) != 0) {
            goto cleanup;
        }
        /* Validation must win over the missing dataset, before any I/O. */
        bad.data_path = "ml_train_test_reporting.txt/missing.txt";
        if (ml_train_setup(&rejected, &bad) != ML_STATUS_INVALID_ARGUMENT ||
            !train_context_is_empty_for_test(&rejected)) {
            ml_train_context_free(&rejected);
            goto cleanup;
        }
    }
    cfg.steps = 3;
    cfg.save_every = 1;
    /* The parent is a regular file, guaranteeing save failure. */
    cfg.ckpt_path = "ml_train_test_reporting.txt/checkpoint.bin";
    if (ml_train_run(&tc, &cfg, &loss) != ML_STATUS_OK || !isfinite(loss) ||
        tc.checkpoint_save_failures != 3u || tc.checkpoint_saves != 0u || tc.adam.step != 3) {
        goto cleanup;
    }
    cfg.steps = 1;
    cfg.ckpt_path = save_path;
    if (ml_train_run(&tc, &cfg, &loss) != ML_STATUS_OK ||
        tc.checkpoint_save_failures != 0u || tc.checkpoint_saves != 1u || tc.adam.step != 4) {
        goto cleanup;
    }
    status = ML_STATUS_OK;
cleanup:
    ml_train_context_free(&tc);
    remove(data_path);
    remove(save_path);
    return status;
}

static int train_test_files_equal(const char* a, const char* b) {
    FILE* fa = fopen(a, "rb");
    FILE* fb = fopen(b, "rb");
    int ca = 0, cb = 0;
    int equal = fa != NULL && fb != NULL;
    if (equal) do {
        ca = fgetc(fa); cb = fgetc(fb);
        if (ca != cb) equal = 0;
    } while (equal && ca != EOF);
    if (fa != NULL) { if (ferror(fa)) equal = 0; fclose(fa); }
    if (fb != NULL) { if (ferror(fb)) equal = 0; fclose(fb); }
    return equal;
}

static ml_status train_test_full_resume(void) {
    const char* data_path = "ml_train_full_resume.txt";
    const char* full_path = "ml_train_full_resume_full.bin";
    const char* split_path = "ml_train_full_resume_split.bin";
    unsigned char data[120];
    ml_train_context tc;
    ml_cli_config cfg;
    ml_status status = ML_STATUS_ERROR;
    f32 loss;
    size_t i;
    int optimizer;
    ml_train_context_set_empty(&tc);
    for (i = 0; i < sizeof(data); ++i) data[i] = (unsigned char)('a' + i % 4);
    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) return ML_STATUS_ERROR;
    for (optimizer = 0; optimizer < 2; ++optimizer) {
        ml_rng saved_train, saved_eval;
        ml_model inference_model;
        ml_model_set_empty(&inference_model);
        remove(full_path); remove(split_path);
        ml_cli_config_set_defaults(&cfg);
        cfg.data_path = data_path;
        cfg.ckpt_path = full_path;
        cfg.ctx = 2; cfg.d_embed = 2; cfg.h_dim = 3; cfg.batch = 2;
        cfg.optimizer = optimizer == 0 ? ML_CLI_OPTIMIZER_SGD : ML_CLI_OPTIMIZER_ADAM;
        cfg.eval_every = 2; cfg.save_every = 3; cfg.steps = 6;
        if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK || ml_train_run(&tc, &cfg, &loss) != ML_STATUS_OK ||
            tc.completed_steps != 6 || tc.checkpoint_saves != 2) goto cleanup;
        ml_train_context_free(&tc);
        cfg.ckpt_path = split_path; cfg.steps = 3;
        if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK || ml_train_run(&tc, &cfg, &loss) != ML_STATUS_OK) goto cleanup;
        saved_train = tc.train_rng; saved_eval = tc.eval_rng;
        ml_train_context_free(&tc);
        if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK || tc.completed_steps != 3 ||
            tc.train_rng.state != saved_train.state || tc.eval_rng.state != saved_eval.state ||
            (optimizer == 1 && tc.adam.step != 3) ||
            ml_train_run(&tc, &cfg, &loss) != ML_STATUS_OK || tc.completed_steps != 6 ||
            tc.checkpoint_saves != 1 || !train_test_files_equal(full_path, split_path)) goto cleanup;
        ml_train_context_free(&tc);
        /* Inference can consume the same full-state file. */
        if (ml_model_load_checkpoint(&inference_model, split_path) != ML_STATUS_OK) goto cleanup;
        ml_model_free(&inference_model);
        cfg.batch = 3;
        if (ml_train_setup(&tc, &cfg) != ML_STATUS_INVALID_ARGUMENT || !train_context_is_empty_for_test(&tc)) goto cleanup;
        cfg.batch = 2;
        data[0] ^= 1u;
        if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK ||
            ml_train_setup(&tc, &cfg) != ML_STATUS_INVALID_ARGUMENT || !train_context_is_empty_for_test(&tc)) goto cleanup;
        data[0] ^= 1u;
        if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) goto cleanup;
    }
    status = ML_STATUS_OK;
cleanup:
    ml_train_context_free(&tc);
    remove(data_path); remove(full_path); remove(split_path);
    return status;
}

static ml_status train_test_checkpoint_rejects_invalid_tokenizer(void) {
    const char* data_path = "ml_train_invalid_tokenizer_data.txt";
    const char* checkpoint_path = "ml_train_invalid_tokenizer.bin";
    const unsigned char data[] = "abcdefghijklmnopqrstuvwxyz";
    ml_cli_config cfg;
    ml_train_context tc;
    ml_status status = ML_STATUS_ERROR;

    ml_train_context_set_empty(&tc);
    (void)remove(checkpoint_path);
    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    make_default_cfg(&cfg, data_path);
    cfg.ckpt_path = checkpoint_path;
    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) goto cleanup;
    tc.dataset.train_n -= 1u;
    tc.dataset.test_n = 1u;
    if (!top_dataset_is_valid(&tc.dataset) ||
        ml_train_save_checkpoint(&tc, &cfg, checkpoint_path) !=
            ML_STATUS_OK) goto cleanup;
    tc.dataset.train_n += tc.dataset.test_n;
    tc.dataset.test_n = 0u;
    tc.dataset.tokenizer.kind = ML_TOKENIZER_KIND_EMPTY;
    if (ml_train_save_checkpoint(&tc, &cfg, checkpoint_path) !=
        ML_STATUS_INVALID_ARGUMENT) goto cleanup;
    if (ml_tokenizer_init_byte(&tc.dataset.tokenizer) != ML_STATUS_OK ||
        ml_train_save_checkpoint(&tc, &cfg, checkpoint_path) != ML_STATUS_OK) {
        goto cleanup;
    }
    status = ML_STATUS_OK;

cleanup:
    ml_train_context_free(&tc);
    (void)remove(data_path);
    (void)remove(checkpoint_path);
    return status;
}

static ml_status train_test_checkpoint_dataset_identity(void) {
    const char* data_path = "ml_train_dataset_identity_data.txt";
    const char* checkpoint_path = "ml_train_dataset_identity.bin";
    const unsigned char data[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    ml_cli_config cfg;
    ml_train_context tc;
    ml_model loaded_model;
    void* extension = NULL;
    size_t extension_bytes = 0u;
    size_t saved_train_n;
    size_t saved_test_n;
    ml_rng checkpoint_train_rng;
    ml_rng checkpoint_eval_rng;
    ml_rng failed_train_rng;
    ml_rng failed_eval_rng;
    uint32_t discarded;
    ml_status status = ML_STATUS_ERROR;

    ml_train_context_set_empty(&tc);
    ml_model_set_empty(&loaded_model);
    (void)remove(checkpoint_path);
    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    make_default_cfg(&cfg, data_path);
    cfg.ckpt_path = checkpoint_path;
    cfg.optimizer = ML_CLI_OPTIMIZER_SGD;
    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) goto cleanup;
    --tc.dataset.train_n;
    tc.dataset.test_n = 1u;
    tc.dataset.identity.version = TOP_DATASET_IDENTITY_VERSION;
    tc.dataset.identity.kind = TOP_DATASET_IDENTITY_KIND_MANIFEST;
    tc.dataset.identity.manifest_format_version = 1u;
    tc.dataset.identity.filter_version = 1u;
    memset(tc.dataset.identity.digest, 0x5a,
           sizeof(tc.dataset.identity.digest));
    tc.completed_steps = 7u;
    saved_train_n = tc.dataset.train_n;
    saved_test_n = tc.dataset.test_n;
    checkpoint_train_rng = tc.train_rng;
    checkpoint_eval_rng = tc.eval_rng;
    if (!top_dataset_is_valid(&tc.dataset) ||
        ml_train_save_checkpoint(&tc, &cfg, checkpoint_path) != ML_STATUS_OK ||
        ml_model_load_checkpoint_extended(&loaded_model, checkpoint_path,
                                          &extension, &extension_bytes) !=
            ML_STATUS_OK) {
        goto cleanup;
    }

    tc.dataset.identity.digest[0] ^= 1u;
    tc.completed_steps = 99u;
    if (!ml_rng_next_u32(&tc.train_rng, &discarded) ||
        !ml_rng_next_u32(&tc.eval_rng, &discarded)) {
        goto cleanup;
    }
    failed_train_rng = tc.train_rng;
    failed_eval_rng = tc.eval_rng;
    if (ml_train_restore_checkpoint(&tc, &cfg, extension, extension_bytes) !=
            ML_STATUS_INVALID_ARGUMENT ||
        tc.completed_steps != 99u ||
        memcmp(&tc.train_rng, &failed_train_rng,
               sizeof(failed_train_rng)) != 0 ||
        memcmp(&tc.eval_rng, &failed_eval_rng, sizeof(failed_eval_rng)) != 0) {
        goto cleanup;
    }
    tc.dataset.identity.digest[0] ^= 1u;
    tc.dataset.train_n += tc.dataset.test_n;
    tc.dataset.test_n = 0u;
    if (!top_dataset_is_valid(&tc.dataset) ||
        ml_train_restore_checkpoint(&tc, &cfg, extension, extension_bytes) !=
            ML_STATUS_INVALID_ARGUMENT ||
        tc.completed_steps != 99u) {
        goto cleanup;
    }
    tc.dataset.train_n = saved_train_n;
    tc.dataset.test_n = saved_test_n;
    if (ml_train_restore_checkpoint(&tc, &cfg, extension, extension_bytes) !=
            ML_STATUS_OK ||
        tc.completed_steps != 7u ||
        memcmp(&tc.train_rng, &checkpoint_train_rng,
               sizeof(checkpoint_train_rng)) != 0 ||
        memcmp(&tc.eval_rng, &checkpoint_eval_rng,
               sizeof(checkpoint_eval_rng)) != 0) {
        goto cleanup;
    }
    status = ML_STATUS_OK;

cleanup:
    free(extension);
    ml_model_free(&loaded_model);
    ml_train_context_free(&tc);
    (void)remove(data_path);
    (void)remove(checkpoint_path);
    return status;
}

static ml_status train_test_checkpoint_tokenizer_migration(void) {
    const char* data_path = "ml_train_tokenizer_migration_data.txt";
    const char* checkpoint_path = "ml_train_tokenizer_migration.bin";
    const unsigned char data[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    ml_cli_config cfg;
    ml_train_context tc;
    ml_model loaded_model;
    void* extension = NULL;
    size_t extension_bytes = 0u;
    unsigned char* legacy = NULL;
    unsigned char* legacy_v2 = NULL;
    unsigned char* corrupt = NULL;
    size_t legacy_bytes;
    size_t legacy_v2_bytes;
    uint32_t legacy_version = 1u;
    uint32_t legacy_v2_version = 2u;
    ml_rng saved_train;
    ml_rng saved_eval;
    uint32_t discarded;
    ml_status status = ML_STATUS_ERROR;

    ml_train_context_set_empty(&tc);
    ml_model_set_empty(&loaded_model);
    (void)remove(checkpoint_path);
    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    make_default_cfg(&cfg, data_path);
    cfg.ckpt_path = checkpoint_path;
    cfg.optimizer = ML_CLI_OPTIMIZER_SGD;
    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK) goto cleanup;
    tc.completed_steps = 7u;
    saved_train = tc.train_rng;
    saved_eval = tc.eval_rng;
    if (ml_train_save_checkpoint(&tc, &cfg, checkpoint_path) != ML_STATUS_OK ||
        ml_model_load_checkpoint_extended(&loaded_model, checkpoint_path,
                                          &extension, &extension_bytes) != ML_STATUS_OK ||
        extension_bytes <= ML_TOKENIZER_SERIALIZED_SIZE) {
        goto cleanup;
    }

    legacy_bytes = extension_bytes - ML_TOKENIZER_SERIALIZED_SIZE -
                   2u * sizeof(uint64_t) - sizeof(top_dataset_identity);
    legacy_v2_bytes = legacy_bytes + ML_TOKENIZER_SERIALIZED_SIZE;
    legacy = (unsigned char*)malloc(legacy_bytes);
    legacy_v2 = (unsigned char*)malloc(legacy_v2_bytes);
    corrupt = (unsigned char*)malloc(extension_bytes);
    if (legacy == NULL || legacy_v2 == NULL || corrupt == NULL) goto cleanup;
    memcpy(legacy, extension, legacy_bytes);
    memcpy(legacy + sizeof(uint32_t), &legacy_version, sizeof(legacy_version));
    memcpy(legacy_v2, extension, legacy_v2_bytes);
    memcpy(legacy_v2 + sizeof(uint32_t), &legacy_v2_version,
           sizeof(legacy_v2_version));
    tc.completed_steps = 99u;
    if (!ml_rng_next_u32(&tc.train_rng, &discarded) ||
        !ml_rng_next_u32(&tc.eval_rng, &discarded) ||
        ml_train_restore_checkpoint(&tc, &cfg, legacy, legacy_bytes) != ML_STATUS_OK ||
        tc.completed_steps != 7u ||
        memcmp(&tc.train_rng, &saved_train, sizeof(saved_train)) != 0 ||
        memcmp(&tc.eval_rng, &saved_eval, sizeof(saved_eval)) != 0) {
        goto cleanup;
    }
    tc.completed_steps = 99u;
    if (!ml_rng_next_u32(&tc.train_rng, &discarded) ||
        !ml_rng_next_u32(&tc.eval_rng, &discarded) ||
        ml_train_restore_checkpoint(&tc, &cfg, legacy_v2,
                                    legacy_v2_bytes) != ML_STATUS_OK ||
        tc.completed_steps != 7u ||
        memcmp(&tc.train_rng, &saved_train, sizeof(saved_train)) != 0 ||
        memcmp(&tc.eval_rng, &saved_eval, sizeof(saved_eval)) != 0) {
        goto cleanup;
    }

    memcpy(corrupt, extension, extension_bytes);
    corrupt[legacy_bytes + 12u] = 99u;
    tc.completed_steps = 123u;
    saved_train = tc.train_rng;
    saved_eval = tc.eval_rng;
    if (ml_train_restore_checkpoint(&tc, &cfg, corrupt, extension_bytes) !=
            ML_STATUS_INVALID_ARGUMENT ||
        tc.completed_steps != 123u ||
        memcmp(&tc.train_rng, &saved_train, sizeof(saved_train)) != 0 ||
        memcmp(&tc.eval_rng, &saved_eval, sizeof(saved_eval)) != 0) {
        goto cleanup;
    }
    status = ML_STATUS_OK;

cleanup:
    free(corrupt);
    free(legacy_v2);
    free(legacy);
    free(extension);
    ml_model_free(&loaded_model);
    ml_train_context_free(&tc);
    (void)remove(data_path);
    (void)remove(checkpoint_path);
    return status;
}

static ml_status train_test_checkpoint_corrupt_adam_is_transactional(void) {
    const char* data_path = "ml_train_corrupt_adam_data.txt";
    const char* checkpoint_path = "ml_train_corrupt_adam.bin";
    const unsigned char data[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    ml_cli_config cfg;
    ml_train_context tc;
    ml_model loaded_model;
    void* extension = NULL;
    size_t extension_bytes = 0u;
    unsigned char* corrupt = NULL;
    f32 not_a_number = (f32)NAN;
    ml_rng saved_train;
    ml_rng saved_eval;
    ml_status status = ML_STATUS_ERROR;

    ml_train_context_set_empty(&tc);
    ml_model_set_empty(&loaded_model);
    (void)remove(checkpoint_path);
    if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }
    make_default_cfg(&cfg, data_path);
    cfg.ckpt_path = checkpoint_path;
    cfg.optimizer = ML_CLI_OPTIMIZER_ADAM;
    if (ml_train_setup(&tc, &cfg) != ML_STATUS_OK ||
        ml_train_save_checkpoint(&tc, &cfg, checkpoint_path) != ML_STATUS_OK ||
        ml_model_load_checkpoint_extended(&loaded_model, checkpoint_path,
                                          &extension, &extension_bytes) != ML_STATUS_OK ||
        extension_bytes < sizeof(not_a_number)) {
        goto cleanup;
    }
    corrupt = (unsigned char*)malloc(extension_bytes);
    if (corrupt == NULL) goto cleanup;
    memcpy(corrupt, extension, extension_bytes);
    memcpy(corrupt + extension_bytes - sizeof(not_a_number),
           &not_a_number, sizeof(not_a_number));
    tc.adam.m_embedding.data[0] = 0.25f;
    tc.adam.v_b2[255] = 0.5f;
    tc.completed_steps = 123u;
    saved_train = tc.train_rng;
    saved_eval = tc.eval_rng;
    if (ml_train_restore_checkpoint(&tc, &cfg, corrupt, extension_bytes) !=
            ML_STATUS_INVALID_ARGUMENT ||
        tc.adam.m_embedding.data[0] != 0.25f || tc.adam.v_b2[255] != 0.5f ||
        tc.completed_steps != 123u ||
        memcmp(&tc.train_rng, &saved_train, sizeof(saved_train)) != 0 ||
        memcmp(&tc.eval_rng, &saved_eval, sizeof(saved_eval)) != 0) {
        goto cleanup;
    }
    status = ML_STATUS_OK;

cleanup:
    free(corrupt);
    free(extension);
    ml_model_free(&loaded_model);
    ml_train_context_free(&tc);
    (void)remove(data_path);
    (void)remove(checkpoint_path);
    return status;
}

static ml_status train_test_locked_checkpoint_and_seed(void) {
    ml_cli_config cfg;
    ml_train_context tc;
    ml_status status;
    ml_cli_config_set_defaults(&cfg);
    cfg.data_path = "missing-seed-validation-input.txt";
    cfg.seed = 4294967297ULL;
    status = ml_train_setup(&tc, &cfg);
    if (status != ML_STATUS_INVALID_ARGUMENT || !train_context_is_empty_for_test(&tc)) {
        ml_train_context_free(&tc);
        return ML_STATUS_ERROR;
    }
#ifdef _WIN32
    {
        const char* data_path = "ml_train_test_locked_data.txt";
        const char* ckpt_path = "ml_train_test_locked.bin";
        const unsigned char data[] = "abcdefghijklmnopqrstuvwxyz";
        HANDLE locked;
        if (write_test_file(data_path, data, sizeof(data)) != ML_STATUS_OK) return ML_STATUS_ERROR;
        locked = CreateFileA(ckpt_path, GENERIC_READ | GENERIC_WRITE, 0, NULL,
                             CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
        if (locked == INVALID_HANDLE_VALUE) {
            remove(data_path);
            return ML_STATUS_ERROR;
        }
        cfg.seed = 42;
        cfg.ctx = 1;
        cfg.d_embed = 1;
        cfg.h_dim = 1;
        cfg.data_path = data_path;
        cfg.ckpt_path = ckpt_path;
        status = ml_train_setup(&tc, &cfg);
        CloseHandle(locked);
        remove(data_path);
        remove(ckpt_path);
        if (status != ML_STATUS_IO_ERROR || !train_context_is_empty_for_test(&tc)) {
            ml_train_context_free(&tc);
            return ML_STATUS_ERROR;
        }
    }
#endif
    return ML_STATUS_OK;
}

ml_status ml_run_train_tests(void) {
    ml_print_separator();
    printf("Running ml_train tests...\n");
    ml_print_separator();
    if (train_test_full_resume() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train full-state exact resume", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    if (train_test_checkpoint_rejects_invalid_tokenizer() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train invalid tokenizer checkpoint", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    if (train_test_checkpoint_dataset_identity() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train dataset identity checkpoint", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    if (train_test_checkpoint_tokenizer_migration() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train tokenizer checkpoint migration", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    if (train_test_checkpoint_corrupt_adam_is_transactional() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train corrupt Adam transaction", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }
    if (train_test_locked_checkpoint_and_seed() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train locked checkpoint and seed", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_setup_happy_path() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train setup-happy-path", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_setup_deterministic_given_same_seed() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train setup-deterministic-given-same-seed", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_setup_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train setup-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_setup_rejects_config_alias() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train setup-rejects-config-alias", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_run_reduces_loss() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train run-reduces-loss", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_eval_cadence_does_not_change_training() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train eval-cadence-does-not-change-training", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_run_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train run-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_eval_loss_reflects_validation_split() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train eval-loss-reflects-validation-split", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_eval_loss_rejects_bad_args() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train eval-loss-rejects-bad-args", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_run_saves_checkpoint_periodically() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train run-saves-checkpoint-periodically", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_setup_resumes_from_existing_checkpoint() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train setup-resumes-from-existing-checkpoint", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_setup_rejects_shape_mismatch_on_resume() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train setup-rejects-shape-mismatch-on-resume", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_setup_fresh_inits_when_no_checkpoint_yet() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train setup-fresh-inits-when-no-checkpoint-yet", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_setup_leaves_adam_empty_for_sgd() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train setup-leaves-adam-empty-for-sgd", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_run_reduces_loss_with_adam() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train run-reduces-loss-with-adam", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_output_overlap() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train loss-output overlap", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    if (train_test_numeric_validation_and_save_reporting() != ML_STATUS_OK) {
        ml_print_test_summary("ml_train numeric validation and save reporting", ML_STATUS_ERROR);
        return ML_STATUS_ERROR;
    }

    ml_print_test_summary("ml_train tests", ML_STATUS_OK);
    return ML_STATUS_OK;
}
