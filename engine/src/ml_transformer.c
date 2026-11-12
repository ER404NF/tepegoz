#include "ml_transformer.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ml_model.h"
#include "ml_rng.h"

_Static_assert(ML_TRANSFORMER_VOCAB_SIZE == ML_MODEL_VOCAB_SIZE,
               "transformer and MLP must share the byte vocabulary size");

/* Each helper checks BEFORE operating and returns 1 on success, 0 on overflow. */
static int ml_transformer_checked_mul(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > SIZE_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int ml_transformer_checked_add(size_t a, size_t b, size_t* out) {
    if (b > SIZE_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

/* *acc += a * b, with both the product and the sum checked. */
static int ml_transformer_acc_product(size_t* acc, size_t a, size_t b) {
    size_t product;

    return ml_transformer_checked_mul(a, b, &product) &&
           ml_transformer_checked_add(*acc, product, acc);
}

static void ml_transformer_mat_set_empty(mat_t* m) {
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

void ml_transformer_set_empty(ml_transformer* model) {
    if (model == NULL) {
        return;
    }

    memset(model, 0, sizeof(*model));
}

ml_status ml_transformer_config_head_dim(const ml_transformer_config* config,
                                         int* out_head_dim) {
    int head_dim;

    if (config == NULL || out_head_dim == NULL || config->d_model <= 0 ||
        config->d_ff <= 0 || config->n_layers <= 0 ||
        config->max_seq_len <= 0 || config->n_heads <= 0 ||
        config->d_model % config->n_heads != 0) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    head_dim = config->d_model / config->n_heads;
    *out_head_dim = head_dim;
    return ML_STATUS_OK;
}

/* Parameters in one block, summed group by group (see ml_transformer.h). */
static int ml_transformer_block_param_count(size_t d, size_t f, size_t* out) {
    size_t count = 0u;
    size_t d_squared;

    if (!ml_transformer_checked_mul(d, d, &d_squared) ||
        !ml_transformer_acc_product(&count, 4u, d_squared) ||  /* w_q, w_k, w_v, w_o: no biases */
        !ml_transformer_acc_product(&count, 4u, d) ||          /* ln1 and ln2 gamma and beta */
        !ml_transformer_acc_product(&count, d, f) ||           /* w_1 */
        !ml_transformer_checked_add(count, f, &count) ||       /* b_1 */
        !ml_transformer_acc_product(&count, f, d) ||           /* w_2 */
        !ml_transformer_checked_add(count, d, &count)) {       /* b_2 */
        return 0;
    }

    *out = count;
    return 1;
}

ml_status ml_transformer_config_param_count(const ml_transformer_config* config,
                                            size_t* out_count) {
    size_t d;
    size_t f;
    size_t n;
    size_t s;
    size_t block;
    size_t all_blocks;
    size_t total = 0u;
    int head_dim;

    if (config == NULL || out_count == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (ml_transformer_config_head_dim(config, &head_dim) != ML_STATUS_OK) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    (void)head_dim;

    d = (size_t)config->d_model;
    f = (size_t)config->d_ff;
    n = (size_t)config->n_layers;
    s = (size_t)config->max_seq_len;

    if (!ml_transformer_block_param_count(d, f, &block) ||
        !ml_transformer_checked_mul(n, block, &all_blocks) ||
        !ml_transformer_acc_product(&total, ML_TRANSFORMER_VOCAB_SIZE, d) ||  /* token embedding */
        !ml_transformer_acc_product(&total, s, d) ||                          /* positional embedding */
        !ml_transformer_checked_add(total, all_blocks, &total) ||
        !ml_transformer_acc_product(&total, 2u, d) ||                         /* final LayerNorm */
        !ml_transformer_acc_product(&total, d, ML_TRANSFORMER_VOCAB_SIZE) ||  /* w_out */
        !ml_transformer_checked_add(total, ML_TRANSFORMER_VOCAB_SIZE, &total)) { /* b_out */
        return ML_STATUS_INVALID_ARGUMENT;
    }

    *out_count = total;
    return ML_STATUS_OK;
}

ml_status ml_transformer_config_param_bytes(const ml_transformer_config* config,
                                            size_t* out_bytes) {
    size_t count;
    size_t bytes;
    ml_status status;

    if (out_bytes == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    status = ml_transformer_config_param_count(config, &count);
    if (status != ML_STATUS_OK) {
        return status;
    }

    if (!ml_transformer_checked_mul(count, sizeof(f32), &bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    *out_bytes = bytes;
    return ML_STATUS_OK;
}

ml_status ml_transformer_param_count(const ml_transformer* model, size_t* out_count) {
    if (model == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    return ml_transformer_config_param_count(&model->config, out_count);
}

ml_status ml_transformer_param_bytes(const ml_transformer* model, size_t* out_bytes) {
    if (model == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    return ml_transformer_config_param_bytes(&model->config, out_bytes);
}

/* ---- Allocation helpers: every buffer goes through the model's allocator ---- */

static void* ml_transformer_alloc_zeroed(const ml_transformer_allocator* allocator,
                                         size_t count, size_t size) {
    if (allocator->calloc_fn != NULL) {
        return allocator->calloc_fn(allocator->ctx, count, size);
    }
    return calloc(count, size);
}

static void ml_transformer_release_buffer(const ml_transformer_allocator* allocator, void* ptr) {
    if (ptr == NULL) {
        return;
    }
    if (allocator->free_fn != NULL) {
        allocator->free_fn(allocator->ctx, ptr);
    } else {
        free(ptr);
    }
}

static void ml_transformer_release_mat(const ml_transformer_allocator* allocator, mat_t* m) {
    ml_transformer_release_buffer(allocator, m->data);
    ml_transformer_mat_set_empty(m);
}

/* Returns 1 on success. On failure *m is left empty. */
static int ml_transformer_alloc_mat(const ml_transformer_allocator* allocator,
                                    mat_t* m, int rows, int cols) {
    size_t count;

    ml_transformer_mat_set_empty(m);
    if (rows <= 0 || cols <= 0 ||
        !ml_transformer_checked_mul((size_t)rows, (size_t)cols, &count)) {
        return 0;
    }

    m->data = (f32*)ml_transformer_alloc_zeroed(allocator, count, sizeof(f32));
    if (m->data == NULL) {
        return 0;
    }

    m->rows = rows;
    m->cols = cols;
    return 1;
}

/* Returns 1 on success. On failure *v is NULL. */
static int ml_transformer_alloc_vec(const ml_transformer_allocator* allocator,
                                    f32** v, int length) {
    *v = NULL;
    if (length <= 0) {
        return 0;
    }

    *v = (f32*)ml_transformer_alloc_zeroed(allocator, (size_t)length, sizeof(f32));
    return *v != NULL;
}

static void ml_transformer_block_set_empty(ml_transformer_block* b) {
    b->ln1_gamma = NULL;
    b->ln1_beta = NULL;
    ml_transformer_mat_set_empty(&b->w_q);
    ml_transformer_mat_set_empty(&b->w_k);
    ml_transformer_mat_set_empty(&b->w_v);
    ml_transformer_mat_set_empty(&b->w_o);
    b->ln2_gamma = NULL;
    b->ln2_beta = NULL;
    ml_transformer_mat_set_empty(&b->w_1);
    b->b_1 = NULL;
    ml_transformer_mat_set_empty(&b->w_2);
    b->b_2 = NULL;
}

static void ml_transformer_block_release(const ml_transformer_allocator* allocator,
                                         ml_transformer_block* b) {
    ml_transformer_release_buffer(allocator, b->ln1_gamma);
    ml_transformer_release_buffer(allocator, b->ln1_beta);
    ml_transformer_release_mat(allocator, &b->w_q);
    ml_transformer_release_mat(allocator, &b->w_k);
    ml_transformer_release_mat(allocator, &b->w_v);
    ml_transformer_release_mat(allocator, &b->w_o);
    ml_transformer_release_buffer(allocator, b->ln2_gamma);
    ml_transformer_release_buffer(allocator, b->ln2_beta);
    ml_transformer_release_mat(allocator, &b->w_1);
    ml_transformer_release_buffer(allocator, b->b_1);
    ml_transformer_release_mat(allocator, &b->w_2);
    ml_transformer_release_buffer(allocator, b->b_2);
    ml_transformer_block_set_empty(b);
}

void ml_transformer_free(ml_transformer* model) {
    ml_transformer_allocator allocator;
    int i;

    if (model == NULL) {
        return;
    }

    /* Copy first: set_empty below clears the allocator stored in the model. */
    allocator = model->allocator;

    if (model->blocks != NULL) {
        for (i = 0; i < model->config.n_layers; ++i) {
            ml_transformer_block_release(&allocator, &model->blocks[i]);
        }
    }
    ml_transformer_release_buffer(&allocator, model->blocks);

    ml_transformer_release_mat(&allocator, &model->token_embedding);
    ml_transformer_release_mat(&allocator, &model->pos_embedding);
    ml_transformer_release_buffer(&allocator, model->ln_f_gamma);
    ml_transformer_release_buffer(&allocator, model->ln_f_beta);
    ml_transformer_release_mat(&allocator, &model->w_out);
    ml_transformer_release_buffer(&allocator, model->b_out);

    ml_transformer_set_empty(model);
}

/* ---- Validity ---- */

#define ML_TRANSFORMER_BLOCK_BUFFERS 12u
#define ML_TRANSFORMER_TAIL_BUFFERS 4u

/*
 * Buffer slots, in layout order: 0 token_embedding, 1 pos_embedding, then 12 per
 * block (ln1_gamma, ln1_beta, w_q, w_k, w_v, w_o, ln2_gamma, ln2_beta, w_1, b_1,
 * w_2, b_2), then ln_f_gamma, ln_f_beta, w_out, b_out. block_slots is the number
 * of per-block slots (n_layers * 12), computed by the caller with an overflow
 * check. Returns the slot's data pointer and its element count as the
 * configuration defines it (not as the possibly corrupted mat_t metadata says).
 * Returns 0 if a count overflows.
 */
static int ml_transformer_buffer_at(const ml_transformer* m, size_t block_slots, size_t slot,
                                    const f32** data, size_t* count) {
    const size_t d = (size_t)m->config.d_model;
    const size_t f = (size_t)m->config.d_ff;
    size_t tail;

    if (slot == 0u) {
        *data = m->token_embedding.data;
        return ml_transformer_checked_mul(ML_TRANSFORMER_VOCAB_SIZE, d, count);
    }
    if (slot == 1u) {
        *data = m->pos_embedding.data;
        return ml_transformer_checked_mul((size_t)m->config.max_seq_len, d, count);
    }

    slot -= 2u;
    if (slot < block_slots) {
        const ml_transformer_block* b = &m->blocks[slot / ML_TRANSFORMER_BLOCK_BUFFERS];

        switch (slot % ML_TRANSFORMER_BLOCK_BUFFERS) {
        case 0: *data = b->ln1_gamma; *count = d; return 1;
        case 1: *data = b->ln1_beta; *count = d; return 1;
        case 2: *data = b->w_q.data; return ml_transformer_checked_mul(d, d, count);
        case 3: *data = b->w_k.data; return ml_transformer_checked_mul(d, d, count);
        case 4: *data = b->w_v.data; return ml_transformer_checked_mul(d, d, count);
        case 5: *data = b->w_o.data; return ml_transformer_checked_mul(d, d, count);
        case 6: *data = b->ln2_gamma; *count = d; return 1;
        case 7: *data = b->ln2_beta; *count = d; return 1;
        case 8: *data = b->w_1.data; return ml_transformer_checked_mul(d, f, count);
        case 9: *data = b->b_1; *count = f; return 1;
        case 10: *data = b->w_2.data; return ml_transformer_checked_mul(f, d, count);
        default: *data = b->b_2; *count = d; return 1;
        }
    }

    tail = slot - block_slots;
    switch (tail) {
    case 0: *data = m->ln_f_gamma; *count = d; return 1;
    case 1: *data = m->ln_f_beta; *count = d; return 1;
    case 2: *data = m->w_out.data; return ml_transformer_checked_mul(d, ML_TRANSFORMER_VOCAB_SIZE, count);
    default: *data = m->b_out; *count = ML_TRANSFORMER_VOCAB_SIZE; return 1;
    }
}

static int ml_transformer_ranges_overlap(const void* a, size_t a_bytes,
                                         const void* b, size_t b_bytes) {
    const uintptr_t a_addr = (uintptr_t)a;
    const uintptr_t b_addr = (uintptr_t)b;

    if (a_addr <= b_addr) {
        return b_addr - a_addr < a_bytes;
    }
    return a_addr - b_addr < b_bytes;
}

static int ml_transformer_mat_has_shape(const mat_t* m, int rows, int cols) {
    return m->data != NULL && m->rows == rows && m->cols == cols;
}

/* Non-NULL pointers and exact documented matrix shapes (steps 3-4 of is_valid). */
static int ml_transformer_shapes_are_valid(const ml_transformer* m) {
    const int d = m->config.d_model;
    const int f = m->config.d_ff;
    int i;

    if (m->blocks == NULL ||
        !ml_transformer_mat_has_shape(&m->token_embedding, ML_TRANSFORMER_VOCAB_SIZE, d) ||
        !ml_transformer_mat_has_shape(&m->pos_embedding, m->config.max_seq_len, d) ||
        m->ln_f_gamma == NULL || m->ln_f_beta == NULL ||
        !ml_transformer_mat_has_shape(&m->w_out, d, ML_TRANSFORMER_VOCAB_SIZE) ||
        m->b_out == NULL) {
        return 0;
    }

    for (i = 0; i < m->config.n_layers; ++i) {
        const ml_transformer_block* b = &m->blocks[i];

        if (b->ln1_gamma == NULL || b->ln1_beta == NULL ||
            b->ln2_gamma == NULL || b->ln2_beta == NULL ||
            b->b_1 == NULL || b->b_2 == NULL ||
            !ml_transformer_mat_has_shape(&b->w_q, d, d) ||
            !ml_transformer_mat_has_shape(&b->w_k, d, d) ||
            !ml_transformer_mat_has_shape(&b->w_v, d, d) ||
            !ml_transformer_mat_has_shape(&b->w_o, d, d) ||
            !ml_transformer_mat_has_shape(&b->w_1, d, f) ||
            !ml_transformer_mat_has_shape(&b->w_2, f, d)) {
            return 0;
        }
    }

    return 1;
}

int ml_transformer_is_valid(const ml_transformer* model) {
    size_t expected_count;
    size_t block_slots;
    size_t slots;
    size_t block_array_bytes;
    size_t sum = 0u;
    size_t i;
    size_t j;

    if (model == NULL) {
        return 0;
    }

    if (model->config.d_model <= 0 || model->config.d_ff <= 0 ||
        model->config.n_layers <= 0 || model->config.max_seq_len <= 0) {
        return 0;
    }

    /* Count first: a corrupted n_layers must be rejected before blocks is read. */
    if (ml_transformer_config_param_count(&model->config, &expected_count) != ML_STATUS_OK ||
        expected_count != model->param_count) {
        return 0;
    }

    if ((model->allocator.calloc_fn == NULL) != (model->allocator.free_fn == NULL)) {
        return 0;
    }

    if (!ml_transformer_shapes_are_valid(model)) {
        return 0;
    }

    if (!ml_transformer_checked_mul((size_t)model->config.n_layers,
                                    ML_TRANSFORMER_BLOCK_BUFFERS, &block_slots) ||
        !ml_transformer_checked_add(block_slots, 2u + ML_TRANSFORMER_TAIL_BUFFERS, &slots) ||
        !ml_transformer_checked_mul((size_t)model->config.n_layers,
                                    sizeof(ml_transformer_block), &block_array_bytes)) {
        return 0;
    }

    /* The blocks array must not overlap the model object it hangs off. */
    if (ml_transformer_ranges_overlap(model, sizeof(*model), model->blocks, block_array_bytes)) {
        return 0;
    }

    for (i = 0; i < slots; ++i) {
        const f32* data_i;
        size_t count_i;
        size_t bytes_i;

        if (!ml_transformer_buffer_at(model, block_slots, i, &data_i, &count_i) ||
            data_i == NULL ||
            !ml_transformer_checked_add(sum, count_i, &sum) ||
            !ml_transformer_checked_mul(count_i, sizeof(f32), &bytes_i)) {
            return 0;
        }

        if (ml_transformer_ranges_overlap(model, sizeof(*model), data_i, bytes_i) ||
            ml_transformer_ranges_overlap(model->blocks, block_array_bytes, data_i, bytes_i)) {
            return 0;
        }

        for (j = i + 1u; j < slots; ++j) {
            const f32* data_j;
            size_t count_j;
            size_t bytes_j;

            if (!ml_transformer_buffer_at(model, block_slots, j, &data_j, &count_j) ||
                data_j == NULL ||
                !ml_transformer_checked_mul(count_j, sizeof(f32), &bytes_j) ||
                ml_transformer_ranges_overlap(data_i, bytes_i, data_j, bytes_j)) {
                return 0;
            }
        }

        if (!all_finite_f32(data_i, count_i)) {
            return 0;
        }
    }

    return sum == model->param_count;
}

/* ---- Initialization ---- */

#define ML_TRANSFORMER_EMBEDDING_BOUND 0.02f

static void ml_transformer_fill_ones(f32* v, int length) {
    int i;

    for (i = 0; i < length; ++i) {
        v[i] = 1.0f;
    }
}

/* Xavier uniform on [-b, b), b = sqrt(6 / (fan_in + fan_out)). */
static ml_status ml_transformer_fill_xavier(mat_t m, ml_rng* rng) {
    const f32 bound = (f32)sqrt(6.0 / ((double)m.rows + (double)m.cols));

    return mat_fill_uniform_random(m, rng, -bound, bound);
}

/* Allocate every buffer of one block (zeroed). Returns 1 on success. */
static int ml_transformer_alloc_block(const ml_transformer_allocator* allocator,
                                      const ml_transformer_config* c,
                                      ml_transformer_block* b) {
    const int d = c->d_model;
    const int f = c->d_ff;

    return ml_transformer_alloc_vec(allocator, &b->ln1_gamma, d) &&
           ml_transformer_alloc_vec(allocator, &b->ln1_beta, d) &&
           ml_transformer_alloc_mat(allocator, &b->w_q, d, d) &&
           ml_transformer_alloc_mat(allocator, &b->w_k, d, d) &&
           ml_transformer_alloc_mat(allocator, &b->w_v, d, d) &&
           ml_transformer_alloc_mat(allocator, &b->w_o, d, d) &&
           ml_transformer_alloc_vec(allocator, &b->ln2_gamma, d) &&
           ml_transformer_alloc_vec(allocator, &b->ln2_beta, d) &&
           ml_transformer_alloc_mat(allocator, &b->w_1, d, f) &&
           ml_transformer_alloc_vec(allocator, &b->b_1, f) &&
           ml_transformer_alloc_mat(allocator, &b->w_2, f, d) &&
           ml_transformer_alloc_vec(allocator, &b->b_2, d);
}

/* Fill the random matrices of one block in the documented order. */
static ml_status ml_transformer_fill_block(ml_transformer_block* b, ml_rng* rng) {
    ml_status status = ml_transformer_fill_xavier(b->w_q, rng);

    if (status == ML_STATUS_OK) status = ml_transformer_fill_xavier(b->w_k, rng);
    if (status == ML_STATUS_OK) status = ml_transformer_fill_xavier(b->w_v, rng);
    if (status == ML_STATUS_OK) status = ml_transformer_fill_xavier(b->w_o, rng);
    if (status == ML_STATUS_OK) status = ml_transformer_fill_xavier(b->w_1, rng);
    if (status == ML_STATUS_OK) status = ml_transformer_fill_xavier(b->w_2, rng);

    return status;
}

/*
 * Check every size init will multiply or allocate: the parameter count, its byte
 * size, and the byte size of the blocks array. Writes *out_count on success.
 */
static ml_status ml_transformer_validate_sizes(const ml_transformer_config* cfg,
                                               size_t* out_count) {
    size_t count;
    size_t bytes;
    size_t block_array_bytes;
    ml_status status = ml_transformer_config_param_bytes(cfg, &bytes);

    if (status != ML_STATUS_OK) {
        return status;
    }

    status = ml_transformer_config_param_count(cfg, &count);
    if (status != ML_STATUS_OK ||
        !ml_transformer_checked_mul((size_t)cfg->n_layers, sizeof(ml_transformer_block),
                                    &block_array_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    *out_count = count;
    return ML_STATUS_OK;
}

ml_status ml_transformer_init_with_allocator(ml_transformer* model,
                                             const ml_transformer_config* config,
                                             uint32_t seed,
                                             const ml_transformer_allocator* allocator) {
    ml_transformer_config cfg = { 0, 0, 0, 0, 0 };
    ml_transformer_allocator alloc = { NULL, NULL, NULL };
    int have_config = 0;
    size_t count;
    ml_rng rng;
    ml_status status;
    int i;

    if (model == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    /* Copy inputs before the reset: config or allocator may point into *model. */
    if (config != NULL) {
        cfg = *config;
        have_config = 1;
    }
    if (allocator != NULL) {
        alloc = *allocator;
    }

    /* First-initialization contract: owns nothing, so nothing is discarded. */
    ml_transformer_set_empty(model);

    if (!have_config || (alloc.calloc_fn == NULL) != (alloc.free_fn == NULL)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    /* Every size is validated before the first allocation. */
    status = ml_transformer_validate_sizes(&cfg, &count);
    if (status != ML_STATUS_OK) {
        return status;
    }

    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, seed)) {
        return ML_STATUS_ERROR;
    }

    /* From here on the model owns what it has allocated; failure calls free. */
    model->config = cfg;
    model->param_count = count;
    model->allocator = alloc;

    model->blocks = (ml_transformer_block*)ml_transformer_alloc_zeroed(
        &alloc, (size_t)cfg.n_layers, sizeof(ml_transformer_block));
    if (model->blocks == NULL) {
        ml_transformer_free(model);
        return ML_STATUS_ERROR;
    }
    for (i = 0; i < cfg.n_layers; ++i) {
        ml_transformer_block_set_empty(&model->blocks[i]);
    }

    if (!ml_transformer_alloc_mat(&alloc, &model->token_embedding,
                                  ML_TRANSFORMER_VOCAB_SIZE, cfg.d_model) ||
        !ml_transformer_alloc_mat(&alloc, &model->pos_embedding,
                                  cfg.max_seq_len, cfg.d_model)) {
        ml_transformer_free(model);
        return ML_STATUS_ERROR;
    }

    for (i = 0; i < cfg.n_layers; ++i) {
        if (!ml_transformer_alloc_block(&alloc, &cfg, &model->blocks[i])) {
            ml_transformer_free(model);
            return ML_STATUS_ERROR;
        }
    }

    if (!ml_transformer_alloc_vec(&alloc, &model->ln_f_gamma, cfg.d_model) ||
        !ml_transformer_alloc_vec(&alloc, &model->ln_f_beta, cfg.d_model) ||
        !ml_transformer_alloc_mat(&alloc, &model->w_out, cfg.d_model,
                                  ML_TRANSFORMER_VOCAB_SIZE) ||
        !ml_transformer_alloc_vec(&alloc, &model->b_out, ML_TRANSFORMER_VOCAB_SIZE)) {
        ml_transformer_free(model);
        return ML_STATUS_ERROR;
    }

    /* Random draws, in the documented fixed order. */
    status = mat_fill_uniform_random(model->token_embedding, &rng,
                                     -ML_TRANSFORMER_EMBEDDING_BOUND,
                                     ML_TRANSFORMER_EMBEDDING_BOUND);
    if (status == ML_STATUS_OK) {
        status = mat_fill_uniform_random(model->pos_embedding, &rng,
                                         -ML_TRANSFORMER_EMBEDDING_BOUND,
                                         ML_TRANSFORMER_EMBEDDING_BOUND);
    }
    for (i = 0; status == ML_STATUS_OK && i < cfg.n_layers; ++i) {
        status = ml_transformer_fill_block(&model->blocks[i], &rng);
    }
    if (status == ML_STATUS_OK) {
        status = ml_transformer_fill_xavier(model->w_out, &rng);
    }

    if (status != ML_STATUS_OK) {
        ml_transformer_free(model);
        return ML_STATUS_ERROR;
    }

    /* LayerNorm gamma = 1. Betas and biases are already exactly 0.0 (zeroed
     * allocation) and consume no random draws. */
    for (i = 0; i < cfg.n_layers; ++i) {
        ml_transformer_fill_ones(model->blocks[i].ln1_gamma, cfg.d_model);
        ml_transformer_fill_ones(model->blocks[i].ln2_gamma, cfg.d_model);
    }
    ml_transformer_fill_ones(model->ln_f_gamma, cfg.d_model);

    return ML_STATUS_OK;
}

ml_status ml_transformer_init(ml_transformer* model,
                              const ml_transformer_config* config,
                              uint32_t seed) {
    return ml_transformer_init_with_allocator(model, config, seed, NULL);
}

/* ---- TR3-B: reusable activation/workspace lifecycle ---- */

void ml_transformer_workspace_set_empty(ml_transformer_workspace* workspace) {
    if (workspace == NULL) {
        return;
    }

    memset(workspace, 0, sizeof(*workspace));
}

static int ml_transformer_workspace_shape_is_valid(const ml_transformer_config* config,
                                                   int batch_size,
                                                   int sequence_length) {
    int head_dim;

    return config != NULL &&
           ml_transformer_config_head_dim(config, &head_dim) == ML_STATUS_OK &&
           head_dim > 0 && batch_size > 0 &&
           sequence_length > 0 && sequence_length <= config->max_seq_len;
}

ml_status ml_transformer_workspace_element_count(const ml_transformer_config* config,
                                                 int batch_size,
                                                 int sequence_length,
                                                 size_t* out_count) {
    size_t rows;
    size_t head_rows;
    size_t attention_width;
    size_t per_layer_width;
    size_t per_layer;
    size_t all_layers;
    size_t shared_width;
    size_t shared;
    size_t total;

    if (out_count == NULL ||
        !ml_transformer_workspace_shape_is_valid(config, batch_size, sequence_length) ||
        !ml_transformer_checked_mul((size_t)batch_size, (size_t)sequence_length, &rows) ||
        !ml_transformer_checked_mul(rows, (size_t)config->n_heads, &head_rows) ||
        !ml_transformer_checked_mul((size_t)config->n_heads,
                                    (size_t)sequence_length, &attention_width) ||
        rows > (size_t)INT_MAX || head_rows > (size_t)INT_MAX) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    /* Per layer: eleven hidden matrices, two feedforward matrices, and one
     * batch-separated attention-probability matrix. */
    if (!ml_transformer_checked_mul(11u, (size_t)config->d_model, &per_layer_width) ||
        !ml_transformer_acc_product(&per_layer_width, 2u, (size_t)config->d_ff) ||
        !ml_transformer_checked_add(per_layer_width, attention_width,
                                    &per_layer_width) ||
        !ml_transformer_checked_mul(rows, per_layer_width, &per_layer) ||
        !ml_transformer_checked_mul((size_t)config->n_layers, per_layer, &all_layers)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    /* Shared: final norm, logits, six d_model scratch matrices, two d_ff
     * scratch matrices, and two attention scratch matrices. */
    shared_width = (size_t)config->d_model;
    if (!ml_transformer_checked_add(shared_width, ML_TRANSFORMER_VOCAB_SIZE,
                                    &shared_width) ||
        !ml_transformer_acc_product(&shared_width, 6u, (size_t)config->d_model) ||
        !ml_transformer_acc_product(&shared_width, 2u, (size_t)config->d_ff) ||
        !ml_transformer_acc_product(&shared_width, 2u, attention_width) ||
        !ml_transformer_checked_mul(rows, shared_width, &shared) ||
        !ml_transformer_checked_add(all_layers, shared, &total)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    *out_count = total;
    return ML_STATUS_OK;
}

ml_status ml_transformer_workspace_byte_size(const ml_transformer_config* config,
                                             int batch_size,
                                             int sequence_length,
                                             size_t* out_bytes) {
    size_t count;
    size_t bytes;
    ml_status status;

    if (out_bytes == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = ml_transformer_workspace_element_count(config, batch_size,
                                                    sequence_length, &count);
    if (status != ML_STATUS_OK ||
        !ml_transformer_checked_mul(count, sizeof(f32), &bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    *out_bytes = bytes;
    return ML_STATUS_OK;
}

static mat_t ml_transformer_workspace_take(f32** cursor, int rows, int cols) {
    mat_t view;

    view.data = *cursor;
    view.rows = rows;
    view.cols = cols;
    *cursor += (size_t)rows * (size_t)cols;
    return view;
}

static void ml_transformer_workspace_bind(ml_transformer_workspace* workspace) {
    const int rows = workspace->batch_size * workspace->sequence_length;
    const int head_rows = rows * workspace->config.n_heads;
    const int d = workspace->config.d_model;
    const int head_dim = d / workspace->config.n_heads;
    const int f = workspace->config.d_ff;
    const int s = workspace->sequence_length;
    f32* cursor = workspace->storage;
    int i;

    for (i = 0; i < workspace->config.n_layers; ++i) {
        ml_transformer_layer_workspace* layer = &workspace->layers[i];

        layer->input = ml_transformer_workspace_take(&cursor, rows, d);
        layer->ln1 = ml_transformer_workspace_take(&cursor, rows, d);
        layer->q = ml_transformer_workspace_take(&cursor, head_rows, head_dim);
        layer->k = ml_transformer_workspace_take(&cursor, head_rows, head_dim);
        layer->v = ml_transformer_workspace_take(&cursor, head_rows, head_dim);
        layer->attention_probs = ml_transformer_workspace_take(&cursor, head_rows, s);
        layer->attention_output = ml_transformer_workspace_take(&cursor, head_rows, head_dim);
        layer->projected_attention = ml_transformer_workspace_take(&cursor, rows, d);
        layer->residual1 = ml_transformer_workspace_take(&cursor, rows, d);
        layer->ln2 = ml_transformer_workspace_take(&cursor, rows, d);
        layer->ff1_pre = ml_transformer_workspace_take(&cursor, rows, f);
        layer->ff1 = ml_transformer_workspace_take(&cursor, rows, f);
        layer->ff2 = ml_transformer_workspace_take(&cursor, rows, d);
        layer->output = ml_transformer_workspace_take(&cursor, rows, d);
    }

    workspace->final_norm = ml_transformer_workspace_take(&cursor, rows, d);
    workspace->logits = ml_transformer_workspace_take(&cursor, rows,
                                                       ML_TRANSFORMER_VOCAB_SIZE);
    workspace->scratch_hidden_a = ml_transformer_workspace_take(&cursor, rows, d);
    workspace->scratch_hidden_b = ml_transformer_workspace_take(&cursor, rows, d);
    workspace->scratch_hidden_c = ml_transformer_workspace_take(&cursor, rows, d);
    workspace->scratch_q = ml_transformer_workspace_take(&cursor, rows, d);
    workspace->scratch_k = ml_transformer_workspace_take(&cursor, rows, d);
    workspace->scratch_v = ml_transformer_workspace_take(&cursor, rows, d);
    workspace->scratch_ff_a = ml_transformer_workspace_take(&cursor, rows, f);
    workspace->scratch_ff_b = ml_transformer_workspace_take(&cursor, rows, f);
    workspace->scratch_attention_a = ml_transformer_workspace_take(&cursor, head_rows, s);
    workspace->scratch_attention_b = ml_transformer_workspace_take(&cursor, head_rows, s);
}

ml_status ml_transformer_workspace_init_with_allocator(
    ml_transformer_workspace* workspace,
    const ml_transformer_config* config,
    int batch_size,
    int sequence_length,
    const ml_transformer_allocator* allocator) {
    ml_transformer_config copied = { 0, 0, 0, 0, 0 };
    ml_transformer_allocator copied_allocator = { NULL, NULL, NULL };
    size_t count;
    size_t layer_bytes;

    if (workspace == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (config != NULL) {
        copied = *config;
    }
    if (allocator != NULL) {
        copied_allocator = *allocator;
    }
    ml_transformer_workspace_set_empty(workspace);

    if (config == NULL ||
        (copied_allocator.calloc_fn == NULL) != (copied_allocator.free_fn == NULL) ||
        ml_transformer_workspace_element_count(&copied, batch_size,
                                               sequence_length, &count) != ML_STATUS_OK ||
        !ml_transformer_checked_mul((size_t)copied.n_layers,
                                    sizeof(ml_transformer_layer_workspace),
                                    &layer_bytes)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    workspace->layers = (ml_transformer_layer_workspace*)ml_transformer_alloc_zeroed(
        &copied_allocator, 1u, layer_bytes);
    if (workspace->layers == NULL) {
        ml_transformer_workspace_set_empty(workspace);
        return ML_STATUS_ERROR;
    }
    workspace->storage = (f32*)ml_transformer_alloc_zeroed(&copied_allocator,
                                                           count, sizeof(f32));
    if (workspace->storage == NULL) {
        ml_transformer_release_buffer(&copied_allocator, workspace->layers);
        ml_transformer_workspace_set_empty(workspace);
        return ML_STATUS_ERROR;
    }

    workspace->config = copied;
    workspace->batch_size = batch_size;
    workspace->sequence_length = sequence_length;
    workspace->element_count = count;
    workspace->allocator = copied_allocator;
    ml_transformer_workspace_bind(workspace);
    return ML_STATUS_OK;
}

ml_status ml_transformer_workspace_init(ml_transformer_workspace* workspace,
                                        const ml_transformer_config* config,
                                        int batch_size,
                                        int sequence_length) {
    return ml_transformer_workspace_init_with_allocator(workspace, config,
                                                        batch_size, sequence_length, NULL);
}

static int ml_transformer_workspace_view_matches(mat_t view, f32** cursor,
                                                 int rows, int cols) {
    if (view.data != *cursor || view.rows != rows || view.cols != cols) {
        return 0;
    }
    *cursor += (size_t)rows * (size_t)cols;
    return 1;
}

int ml_transformer_workspace_is_valid(const ml_transformer_workspace* workspace) {
    size_t expected;
    size_t layer_bytes;
    size_t storage_bytes;
    f32* cursor;
    int rows;
    int head_rows;
    int head_dim;
    int i;

    if (workspace == NULL || workspace->layers == NULL || workspace->storage == NULL ||
        ((workspace->allocator.calloc_fn == NULL) !=
         (workspace->allocator.free_fn == NULL)) ||
        ml_transformer_workspace_element_count(&workspace->config,
                                               workspace->batch_size,
                                               workspace->sequence_length,
                                               &expected) != ML_STATUS_OK ||
        expected != workspace->element_count ||
        !ml_transformer_checked_mul((size_t)workspace->config.n_layers,
                                    sizeof(ml_transformer_layer_workspace),
                                    &layer_bytes) ||
        !ml_transformer_checked_mul(expected, sizeof(f32), &storage_bytes) ||
        ml_transformer_ranges_overlap(workspace, sizeof(*workspace),
                                      workspace->layers, layer_bytes) ||
        ml_transformer_ranges_overlap(workspace, sizeof(*workspace),
                                      workspace->storage, storage_bytes) ||
        ml_transformer_ranges_overlap(workspace->layers, layer_bytes,
                                      workspace->storage, storage_bytes) ||
        !all_finite_f32(workspace->storage, expected)) {
        return 0;
    }

    rows = workspace->batch_size * workspace->sequence_length;
    head_rows = rows * workspace->config.n_heads;
    head_dim = workspace->config.d_model / workspace->config.n_heads;
    cursor = workspace->storage;
    for (i = 0; i < workspace->config.n_layers; ++i) {
        const ml_transformer_layer_workspace* layer = &workspace->layers[i];
        const int d = workspace->config.d_model;
        const int f = workspace->config.d_ff;
        const int s = workspace->sequence_length;

        if (!ml_transformer_workspace_view_matches(layer->input, &cursor, rows, d) ||
            !ml_transformer_workspace_view_matches(layer->ln1, &cursor, rows, d) ||
            !ml_transformer_workspace_view_matches(layer->q, &cursor, head_rows, head_dim) ||
            !ml_transformer_workspace_view_matches(layer->k, &cursor, head_rows, head_dim) ||
            !ml_transformer_workspace_view_matches(layer->v, &cursor, head_rows, head_dim) ||
            !ml_transformer_workspace_view_matches(layer->attention_probs, &cursor, head_rows, s) ||
            !ml_transformer_workspace_view_matches(layer->attention_output, &cursor, head_rows, head_dim) ||
            !ml_transformer_workspace_view_matches(layer->projected_attention, &cursor, rows, d) ||
            !ml_transformer_workspace_view_matches(layer->residual1, &cursor, rows, d) ||
            !ml_transformer_workspace_view_matches(layer->ln2, &cursor, rows, d) ||
            !ml_transformer_workspace_view_matches(layer->ff1_pre, &cursor, rows, f) ||
            !ml_transformer_workspace_view_matches(layer->ff1, &cursor, rows, f) ||
            !ml_transformer_workspace_view_matches(layer->ff2, &cursor, rows, d) ||
            !ml_transformer_workspace_view_matches(layer->output, &cursor, rows, d)) {
            return 0;
        }
    }

    return ml_transformer_workspace_view_matches(workspace->final_norm, &cursor, rows,
                                                 workspace->config.d_model) &&
           ml_transformer_workspace_view_matches(workspace->logits, &cursor, rows,
                                                 ML_TRANSFORMER_VOCAB_SIZE) &&
           ml_transformer_workspace_view_matches(workspace->scratch_hidden_a, &cursor, rows,
                                                 workspace->config.d_model) &&
           ml_transformer_workspace_view_matches(workspace->scratch_hidden_b, &cursor, rows,
                                                 workspace->config.d_model) &&
           ml_transformer_workspace_view_matches(workspace->scratch_hidden_c, &cursor, rows,
                                                 workspace->config.d_model) &&
           ml_transformer_workspace_view_matches(workspace->scratch_q, &cursor, rows,
                                                 workspace->config.d_model) &&
           ml_transformer_workspace_view_matches(workspace->scratch_k, &cursor, rows,
                                                 workspace->config.d_model) &&
           ml_transformer_workspace_view_matches(workspace->scratch_v, &cursor, rows,
                                                 workspace->config.d_model) &&
           ml_transformer_workspace_view_matches(workspace->scratch_ff_a, &cursor, rows,
                                                 workspace->config.d_ff) &&
           ml_transformer_workspace_view_matches(workspace->scratch_ff_b, &cursor, rows,
                                                 workspace->config.d_ff) &&
           ml_transformer_workspace_view_matches(workspace->scratch_attention_a, &cursor, head_rows,
                                                 workspace->sequence_length) &&
           ml_transformer_workspace_view_matches(workspace->scratch_attention_b, &cursor, head_rows,
                                                 workspace->sequence_length) &&
           cursor == workspace->storage + expected;
}

ml_status ml_transformer_workspace_reset(ml_transformer_workspace* workspace) {
    if (!ml_transformer_workspace_is_valid(workspace)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    memset(workspace->storage, 0, workspace->element_count * sizeof(f32));
    return ML_STATUS_OK;
}

void ml_transformer_workspace_free(ml_transformer_workspace* workspace) {
    ml_transformer_allocator allocator;

    if (workspace == NULL) {
        return;
    }
    allocator = workspace->allocator;
    ml_transformer_release_buffer(&allocator, workspace->storage);
    ml_transformer_release_buffer(&allocator, workspace->layers);
    ml_transformer_workspace_set_empty(workspace);
}

/* ---- TR3-C/D: allocation-free block and model forward ---- */

static size_t ml_transformer_mat_elements(mat_t m) {
    return (size_t)m.rows * (size_t)m.cols;
}

static int ml_transformer_mat_shape(mat_t m, int rows, int cols) {
    return m.data != NULL && m.rows == rows && m.cols == cols;
}

static int ml_transformer_mat_overlap(mat_t a, mat_t b) {
    return ml_transformer_ranges_overlap(a.data,
                                         ml_transformer_mat_elements(a) * sizeof(f32),
                                         b.data,
                                         ml_transformer_mat_elements(b) * sizeof(f32));
}

static int ml_transformer_head_layout(mat_t packed,
                                      mat_t head_major,
                                      int batch_size,
                                      int sequence_length,
                                      int n_heads,
                                      int* out_head_dim) {
    size_t packed_rows;
    size_t head_rows;
    int head_dim;

    if (out_head_dim == NULL || batch_size <= 0 || sequence_length <= 0 ||
        n_heads <= 0 || packed.cols <= 0 || packed.cols % n_heads != 0 ||
        !ml_transformer_checked_mul((size_t)batch_size,
                                    (size_t)sequence_length, &packed_rows) ||
        !ml_transformer_checked_mul(packed_rows, (size_t)n_heads, &head_rows) ||
        packed_rows > (size_t)INT_MAX || head_rows > (size_t)INT_MAX) {
        return 0;
    }

    head_dim = packed.cols / n_heads;
    if (!ml_transformer_mat_shape(packed, (int)packed_rows, packed.cols) ||
        !ml_transformer_mat_shape(head_major, (int)head_rows, head_dim) ||
        ml_transformer_mat_overlap(packed, head_major)) {
        return 0;
    }

    *out_head_dim = head_dim;
    return 1;
}

ml_status ml_transformer_split_heads(mat_t head_major,
                                     mat_t packed,
                                     int batch_size,
                                     int sequence_length,
                                     int n_heads) {
    int head_dim;
    int batch;
    int head;
    int position;
    int channel;

    if (!ml_transformer_head_layout(packed, head_major, batch_size,
                                    sequence_length, n_heads, &head_dim)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (batch = 0; batch < batch_size; ++batch) {
        for (head = 0; head < n_heads; ++head) {
            for (position = 0; position < sequence_length; ++position) {
                const f32* source = packed.data +
                    (size_t)(batch * sequence_length + position) * (size_t)packed.cols +
                    (size_t)head * (size_t)head_dim;
                f32* destination = head_major.data +
                    (size_t)((batch * n_heads + head) * sequence_length + position) *
                        (size_t)head_dim;
                for (channel = 0; channel < head_dim; ++channel) {
                    destination[channel] = source[channel];
                }
            }
        }
    }
    return ML_STATUS_OK;
}

ml_status ml_transformer_merge_heads(mat_t packed,
                                     mat_t head_major,
                                     int batch_size,
                                     int sequence_length,
                                     int n_heads) {
    int head_dim;
    int batch;
    int head;
    int position;
    int channel;

    if (!ml_transformer_head_layout(packed, head_major, batch_size,
                                    sequence_length, n_heads, &head_dim)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (batch = 0; batch < batch_size; ++batch) {
        for (head = 0; head < n_heads; ++head) {
            for (position = 0; position < sequence_length; ++position) {
                f32* destination = packed.data +
                    (size_t)(batch * sequence_length + position) * (size_t)packed.cols +
                    (size_t)head * (size_t)head_dim;
                const f32* source = head_major.data +
                    (size_t)((batch * n_heads + head) * sequence_length + position) *
                        (size_t)head_dim;
                for (channel = 0; channel < head_dim; ++channel) {
                    destination[channel] = source[channel];
                }
            }
        }
    }
    return ML_STATUS_OK;
}

static ml_status ml_transformer_add(mat_t output, mat_t a, mat_t b) {
    size_t i;
    size_t count;

    if (!ml_transformer_mat_shape(output, a.rows, a.cols) ||
        !ml_transformer_mat_shape(b, a.rows, a.cols) ||
        ml_transformer_mat_overlap(output, a) || ml_transformer_mat_overlap(output, b) ||
        !all_finite_f32(a.data, ml_transformer_mat_elements(a)) ||
        !all_finite_f32(b.data, ml_transformer_mat_elements(b))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    count = ml_transformer_mat_elements(a);
    for (i = 0; i < count; ++i) {
        const double value = (double)a.data[i] + (double)b.data[i];
        if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
            return ML_STATUS_INVALID_STATE;
        }
    }
    for (i = 0; i < count; ++i) output.data[i] = a.data[i] + b.data[i];
    return ML_STATUS_OK;
}

static ml_status ml_transformer_layernorm_forward(mat_t output,
                                                  mat_t input,
                                                  const f32* gamma,
                                                  const f32* beta) {
    int r;
    int c;

    if (!ml_transformer_mat_shape(output, input.rows, input.cols) ||
        gamma == NULL || beta == NULL || ml_transformer_mat_overlap(output, input) ||
        !all_finite_f32(input.data, ml_transformer_mat_elements(input)) ||
        !all_finite_f32(gamma, (size_t)input.cols) ||
        !all_finite_f32(beta, (size_t)input.cols)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    for (r = 0; r < input.rows; ++r) {
        const f32* row = input.data + (size_t)r * (size_t)input.cols;
        double sum = 0.0;
        double mean;
        double variance = 0.0;
        double inv_std;

        for (c = 0; c < input.cols; ++c) sum += (double)row[c];
        mean = sum / (double)input.cols;
        for (c = 0; c < input.cols; ++c) {
            const double centered = (double)row[c] - mean;
            variance += centered * centered;
        }
        variance /= (double)input.cols;
        inv_std = 1.0 / sqrt(variance + (double)ML_TRANSFORMER_LAYERNORM_EPSILON);
        if (!isfinite(mean) || !isfinite(variance) || !isfinite(inv_std)) {
            return ML_STATUS_INVALID_STATE;
        }
        for (c = 0; c < input.cols; ++c) {
            const double value = ((double)row[c] - mean) * inv_std *
                                 (double)gamma[c] + (double)beta[c];
            if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
                return ML_STATUS_INVALID_STATE;
            }
        }
    }

    for (r = 0; r < input.rows; ++r) {
        const f32* row = input.data + (size_t)r * (size_t)input.cols;
        f32* out = output.data + (size_t)r * (size_t)output.cols;
        double sum = 0.0;
        double mean;
        double variance = 0.0;
        double inv_std;

        for (c = 0; c < input.cols; ++c) sum += (double)row[c];
        mean = sum / (double)input.cols;
        for (c = 0; c < input.cols; ++c) {
            const double centered = (double)row[c] - mean;
            variance += centered * centered;
        }
        variance /= (double)input.cols;
        inv_std = 1.0 / sqrt(variance + (double)ML_TRANSFORMER_LAYERNORM_EPSILON);
        for (c = 0; c < input.cols; ++c) {
            out[c] = (f32)(((double)row[c] - mean) * inv_std *
                           (double)gamma[c] + (double)beta[c]);
        }
    }
    return ML_STATUS_OK;
}

static ml_status ml_transformer_attention_forward(
    ml_transformer_layer_workspace* layer,
    int batch_size,
    int sequence_length,
    int n_heads) {
    const int head_dim = layer->q.cols;
    const double scale = 1.0 / sqrt((double)head_dim);
    int b;
    int h;
    int i;
    int j;
    int c;

    if (!all_finite_f32(layer->q.data, ml_transformer_mat_elements(layer->q)) ||
        !all_finite_f32(layer->k.data, ml_transformer_mat_elements(layer->k)) ||
        !all_finite_f32(layer->v.data, ml_transformer_mat_elements(layer->v))) {
        return ML_STATUS_INVALID_STATE;
    }
    for (b = 0; b < batch_size; ++b) {
        for (h = 0; h < n_heads; ++h) {
            const int head_base = (b * n_heads + h) * sequence_length;
            for (i = 0; i < sequence_length; ++i) {
                const int row = head_base + i;
                f32* probabilities = layer->attention_probs.data +
                                     (size_t)row * (size_t)sequence_length;
                double max_score = -INFINITY;
                double sum = 0.0;

                for (j = 0; j < sequence_length; ++j) {
                    if (j > i) {
                        probabilities[j] = -INFINITY;
                    } else {
                        double dot = 0.0;
                        const f32* q = layer->q.data +
                                       (size_t)row * (size_t)head_dim;
                        const f32* k = layer->k.data +
                                       (size_t)(head_base + j) * (size_t)head_dim;
                        for (c = 0; c < head_dim; ++c) {
                            dot += (double)q[c] * (double)k[c];
                        }
                        dot *= scale;
                        if (!isfinite(dot) || fabs(dot) > (double)FLT_MAX) {
                            return ML_STATUS_INVALID_STATE;
                        }
                        probabilities[j] = (f32)dot;
                        if (dot > max_score) max_score = dot;
                    }
                }
                for (j = 0; j <= i; ++j) {
                    const double value = exp((double)probabilities[j] - max_score);
                    probabilities[j] = (f32)value;
                    sum += value;
                }
                if (!(sum > 0.0) || !isfinite(sum)) return ML_STATUS_INVALID_STATE;
                for (j = 0; j <= i; ++j) {
                    probabilities[j] = (f32)((double)probabilities[j] / sum);
                }
                for (j = i + 1; j < sequence_length; ++j) probabilities[j] = 0.0f;

                for (c = 0; c < head_dim; ++c) {
                    double value = 0.0;
                    for (j = 0; j <= i; ++j) {
                        const f32* v = layer->v.data +
                                       (size_t)(head_base + j) * (size_t)head_dim;
                        value += (double)probabilities[j] * (double)v[c];
                    }
                    if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
                        return ML_STATUS_INVALID_STATE;
                    }
                    layer->attention_output.data[
                        (size_t)row * (size_t)head_dim + (size_t)c] = (f32)value;
                }
            }
        }
    }
    return ML_STATUS_OK;
}

ml_status ml_transformer_block_forward(const ml_transformer* model,
                                       int layer_index,
                                       mat_t input,
                                       mat_t output,
                                       ml_transformer_workspace* workspace) {
    ml_transformer_layer_workspace* layer;
    const ml_transformer_block* block;
    const int rows = workspace != NULL
                         ? workspace->batch_size * workspace->sequence_length
                         : 0;
    ml_status status;

    if (!ml_transformer_is_valid(model) || !ml_transformer_workspace_is_valid(workspace) ||
        layer_index < 0 || layer_index >= model->config.n_layers ||
        memcmp(&model->config, &workspace->config, sizeof(model->config)) != 0 ||
        !ml_transformer_mat_shape(input, rows, model->config.d_model) ||
        !ml_transformer_mat_shape(output, rows, model->config.d_model) ||
        !all_finite_f32(input.data, ml_transformer_mat_elements(input))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    layer = &workspace->layers[layer_index];
    block = &model->blocks[layer_index];
    if ((output.data != layer->output.data && ml_transformer_mat_overlap(output, layer->output)) ||
        ml_transformer_mat_overlap(output, input)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    status = mat_copy(layer->input, input);
    if (status == ML_STATUS_OK) {
        status = ml_transformer_layernorm_forward(layer->ln1, layer->input,
                                                  block->ln1_gamma, block->ln1_beta);
    }
    if (status == ML_STATUS_OK) {
        status = mat_matmul(workspace->scratch_hidden_a, layer->ln1, block->w_q);
    }
    if (status == ML_STATUS_OK) {
        status = ml_transformer_split_heads(layer->q, workspace->scratch_hidden_a,
                                            workspace->batch_size,
                                            workspace->sequence_length,
                                            model->config.n_heads);
    }
    if (status == ML_STATUS_OK) {
        status = mat_matmul(workspace->scratch_hidden_a, layer->ln1, block->w_k);
    }
    if (status == ML_STATUS_OK) {
        status = ml_transformer_split_heads(layer->k, workspace->scratch_hidden_a,
                                            workspace->batch_size,
                                            workspace->sequence_length,
                                            model->config.n_heads);
    }
    if (status == ML_STATUS_OK) {
        status = mat_matmul(workspace->scratch_hidden_a, layer->ln1, block->w_v);
    }
    if (status == ML_STATUS_OK) {
        status = ml_transformer_split_heads(layer->v, workspace->scratch_hidden_a,
                                            workspace->batch_size,
                                            workspace->sequence_length,
                                            model->config.n_heads);
    }
    if (status == ML_STATUS_OK) {
        status = ml_transformer_attention_forward(layer, workspace->batch_size,
                                                  workspace->sequence_length,
                                                  model->config.n_heads);
    }
    if (status == ML_STATUS_OK) {
        status = ml_transformer_merge_heads(workspace->scratch_hidden_a,
                                            layer->attention_output,
                                            workspace->batch_size,
                                            workspace->sequence_length,
                                            model->config.n_heads);
    }
    if (status == ML_STATUS_OK) {
        status = mat_matmul(layer->projected_attention,
                            workspace->scratch_hidden_a, block->w_o);
    }
    if (status == ML_STATUS_OK) {
        status = ml_transformer_add(layer->residual1, layer->input,
                                    layer->projected_attention);
    }
    if (status == ML_STATUS_OK) {
        status = ml_transformer_layernorm_forward(layer->ln2, layer->residual1,
                                                  block->ln2_gamma, block->ln2_beta);
    }
    if (status == ML_STATUS_OK) status = mat_matmul(layer->ff1_pre, layer->ln2, block->w_1);
    if (status == ML_STATUS_OK) status = mat_add_bias_rowwise(layer->ff1_pre, block->b_1);
    if (status == ML_STATUS_OK) {
        status = mat_copy(layer->ff1, layer->ff1_pre);
        if (status == ML_STATUS_OK) mat_relu_inplace(layer->ff1);
    }
    if (status == ML_STATUS_OK) status = mat_matmul(layer->ff2, layer->ff1, block->w_2);
    if (status == ML_STATUS_OK) status = mat_add_bias_rowwise(layer->ff2, block->b_2);
    if (status == ML_STATUS_OK) {
        status = ml_transformer_add(layer->output, layer->residual1, layer->ff2);
    }
    if (status == ML_STATUS_OK && output.data != layer->output.data) {
        status = mat_copy(output, layer->output);
    }
    return status;
}

ml_status ml_transformer_forward(const ml_transformer* model,
                                 const uint8_t* tokens,
                                 size_t token_count,
                                 int batch_size,
                                 int sequence_length,
                                 mat_t logits,
                                 ml_transformer_workspace* workspace) {
    size_t rows;
    size_t r;
    int c;
    int layer_index;
    mat_t current;
    ml_status status;

    if (!ml_transformer_is_valid(model) || tokens == NULL ||
        !ml_transformer_workspace_is_valid(workspace) ||
        batch_size != workspace->batch_size ||
        sequence_length != workspace->sequence_length ||
        memcmp(&model->config, &workspace->config, sizeof(model->config)) != 0 ||
        !ml_transformer_checked_mul((size_t)batch_size, (size_t)sequence_length, &rows) ||
        token_count != rows ||
        !ml_transformer_mat_shape(logits, (int)rows, ML_TRANSFORMER_VOCAB_SIZE)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    if (logits.data != workspace->logits.data &&
        ml_transformer_ranges_overlap(logits.data, rows * ML_TRANSFORMER_VOCAB_SIZE * sizeof(f32),
                                      workspace->storage,
                                      workspace->element_count * sizeof(f32))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = ml_transformer_workspace_reset(workspace);
    if (status != ML_STATUS_OK) return status;

    current = workspace->layers[0].input;
    for (r = 0; r < rows; ++r) {
        const int position = (int)(r % (size_t)sequence_length);
        const f32* token_row = model->token_embedding.data +
                               (size_t)tokens[r] * (size_t)model->config.d_model;
        const f32* position_row = model->pos_embedding.data +
                                  (size_t)position * (size_t)model->config.d_model;
        for (c = 0; c < model->config.d_model; ++c) {
            const double value = (double)token_row[c] + (double)position_row[c];
            if (!isfinite(value) || fabs(value) > (double)FLT_MAX) {
                return ML_STATUS_INVALID_STATE;
            }
            current.data[r * (size_t)current.cols + (size_t)c] = (f32)value;
        }
    }

    for (layer_index = 0; layer_index < model->config.n_layers; ++layer_index) {
        mat_t destination = workspace->layers[layer_index].output;
        status = ml_transformer_block_forward(model, layer_index, current,
                                              destination, workspace);
        if (status != ML_STATUS_OK) return status;
        current = destination;
    }
    status = ml_transformer_layernorm_forward(workspace->final_norm, current,
                                              model->ln_f_gamma, model->ln_f_beta);
    if (status == ML_STATUS_OK) {
        status = mat_matmul(workspace->logits, workspace->final_norm, model->w_out);
    }
    if (status == ML_STATUS_OK) status = mat_add_bias_rowwise(workspace->logits, model->b_out);
    if (status == ML_STATUS_OK && logits.data != workspace->logits.data) {
        status = mat_copy(logits, workspace->logits);
    }
    return status;
}

/* ---- TR3-E: gradient lifecycle and complete backward pass ---- */

static void ml_transformer_zero_model_buffers(ml_transformer* values) {
    int i;

    mat_zero(values->token_embedding);
    mat_zero(values->pos_embedding);
    for (i = 0; i < values->config.n_layers; ++i) {
        ml_transformer_block* b = &values->blocks[i];
        memset(b->ln1_gamma, 0, (size_t)values->config.d_model * sizeof(f32));
        memset(b->ln1_beta, 0, (size_t)values->config.d_model * sizeof(f32));
        mat_zero(b->w_q); mat_zero(b->w_k); mat_zero(b->w_v); mat_zero(b->w_o);
        memset(b->ln2_gamma, 0, (size_t)values->config.d_model * sizeof(f32));
        memset(b->ln2_beta, 0, (size_t)values->config.d_model * sizeof(f32));
        mat_zero(b->w_1);
        memset(b->b_1, 0, (size_t)values->config.d_ff * sizeof(f32));
        mat_zero(b->w_2);
        memset(b->b_2, 0, (size_t)values->config.d_model * sizeof(f32));
    }
    memset(values->ln_f_gamma, 0, (size_t)values->config.d_model * sizeof(f32));
    memset(values->ln_f_beta, 0, (size_t)values->config.d_model * sizeof(f32));
    mat_zero(values->w_out);
    memset(values->b_out, 0, ML_TRANSFORMER_VOCAB_SIZE * sizeof(f32));
}

void ml_transformer_gradients_set_empty(ml_transformer_gradients* gradients) {
    if (gradients != NULL) ml_transformer_set_empty(&gradients->values);
}

ml_status ml_transformer_gradients_init(ml_transformer_gradients* gradients,
                                        const ml_transformer_config* config) {
    ml_status status;

    if (gradients == NULL) return ML_STATUS_INVALID_ARGUMENT;
    ml_transformer_gradients_set_empty(gradients);
    status = ml_transformer_init(&gradients->values, config, 1u);
    if (status == ML_STATUS_OK) ml_transformer_zero_model_buffers(&gradients->values);
    return status;
}

int ml_transformer_gradients_is_valid(const ml_transformer_gradients* gradients,
                                      const ml_transformer* model) {
    return gradients != NULL && ml_transformer_is_valid(model) &&
           ml_transformer_is_valid(&gradients->values) &&
           memcmp(&gradients->values.config, &model->config,
                  sizeof(model->config)) == 0;
}

ml_status ml_transformer_gradients_zero(ml_transformer_gradients* gradients) {
    if (gradients == NULL || !ml_transformer_is_valid(&gradients->values)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    ml_transformer_zero_model_buffers(&gradients->values);
    return ML_STATUS_OK;
}

void ml_transformer_gradients_free(ml_transformer_gradients* gradients) {
    if (gradients != NULL) ml_transformer_free(&gradients->values);
}

static ml_status ml_transformer_linear_backward(mat_t dx,
                                                mat_t dw,
                                                mat_t x,
                                                mat_t w,
                                                mat_t dy) {
    int r;
    int i;
    int o;

    if (!ml_transformer_mat_shape(dx, x.rows, x.cols) ||
        !ml_transformer_mat_shape(dw, w.rows, w.cols) || x.cols != w.rows ||
        !ml_transformer_mat_shape(dy, x.rows, w.cols)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    mat_zero(dx);
    for (i = 0; i < w.rows; ++i) {
        for (o = 0; o < w.cols; ++o) {
            double sum = 0.0;
            for (r = 0; r < x.rows; ++r) {
                sum += (double)x.data[(size_t)r * (size_t)x.cols + (size_t)i] *
                       (double)dy.data[(size_t)r * (size_t)dy.cols + (size_t)o];
            }
            dw.data[(size_t)i * (size_t)dw.cols + (size_t)o] += (f32)sum;
        }
    }
    for (r = 0; r < x.rows; ++r) {
        for (i = 0; i < x.cols; ++i) {
            double sum = 0.0;
            for (o = 0; o < w.cols; ++o) {
                sum += (double)dy.data[(size_t)r * (size_t)dy.cols + (size_t)o] *
                       (double)w.data[(size_t)i * (size_t)w.cols + (size_t)o];
            }
            dx.data[(size_t)r * (size_t)dx.cols + (size_t)i] = (f32)sum;
        }
    }
    return all_finite_f32(dx.data, ml_transformer_mat_elements(dx)) &&
                   all_finite_f32(dw.data, ml_transformer_mat_elements(dw))
               ? ML_STATUS_OK
               : ML_STATUS_INVALID_STATE;
}

static void ml_transformer_bias_backward(f32* db, mat_t dy) {
    int r;
    int c;

    for (c = 0; c < dy.cols; ++c) {
        double sum = 0.0;
        for (r = 0; r < dy.rows; ++r) {
            sum += (double)dy.data[(size_t)r * (size_t)dy.cols + (size_t)c];
        }
        db[c] += (f32)sum;
    }
}

static ml_status ml_transformer_layernorm_backward(
    mat_t dx,
    f32* dgamma,
    f32* dbeta,
    mat_t x,
    const f32* gamma,
    mat_t dy) {
    int r;
    int c;

    if (!ml_transformer_mat_shape(dx, x.rows, x.cols) ||
        !ml_transformer_mat_shape(dy, x.rows, x.cols) ||
        dgamma == NULL || dbeta == NULL || gamma == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    mat_zero(dx);
    for (r = 0; r < x.rows; ++r) {
        const f32* row_x = x.data + (size_t)r * (size_t)x.cols;
        const f32* row_dy = dy.data + (size_t)r * (size_t)dy.cols;
        f32* row_dx = dx.data + (size_t)r * (size_t)dx.cols;
        double mean = 0.0;
        double variance = 0.0;
        double inv_std;
        double mean_dxhat = 0.0;
        double mean_dxhat_xhat = 0.0;

        for (c = 0; c < x.cols; ++c) mean += (double)row_x[c];
        mean /= (double)x.cols;
        for (c = 0; c < x.cols; ++c) {
            const double centered = (double)row_x[c] - mean;
            variance += centered * centered;
        }
        variance /= (double)x.cols;
        inv_std = 1.0 / sqrt(variance + (double)ML_TRANSFORMER_LAYERNORM_EPSILON);
        for (c = 0; c < x.cols; ++c) {
            const double xhat = ((double)row_x[c] - mean) * inv_std;
            const double dxhat = (double)row_dy[c] * (double)gamma[c];
            mean_dxhat += dxhat;
            mean_dxhat_xhat += dxhat * xhat;
            dgamma[c] += (f32)((double)row_dy[c] * xhat);
            dbeta[c] += row_dy[c];
        }
        mean_dxhat /= (double)x.cols;
        mean_dxhat_xhat /= (double)x.cols;
        for (c = 0; c < x.cols; ++c) {
            const double xhat = ((double)row_x[c] - mean) * inv_std;
            const double dxhat = (double)row_dy[c] * (double)gamma[c];
            row_dx[c] = (f32)(inv_std *
                              (dxhat - mean_dxhat - xhat * mean_dxhat_xhat));
        }
    }
    return all_finite_f32(dx.data, ml_transformer_mat_elements(dx)) &&
                   all_finite_f32(dgamma, (size_t)x.cols) &&
                   all_finite_f32(dbeta, (size_t)x.cols)
               ? ML_STATUS_OK
               : ML_STATUS_INVALID_STATE;
}

static ml_status ml_transformer_attention_backward(
    ml_transformer_layer_workspace* layer,
    mat_t dout,
    ml_transformer_workspace* workspace) {
    const int batch = workspace->batch_size;
    const int sequence = workspace->sequence_length;
    const int d = workspace->config.d_model;
    const int n_heads = workspace->config.n_heads;
    const int head_dim = d / n_heads;
    const double scale = 1.0 / sqrt((double)head_dim);
    int b;
    int h;
    int i;
    int j;
    int c;

    mat_zero(workspace->scratch_q);
    mat_zero(workspace->scratch_k);
    mat_zero(workspace->scratch_v);
    mat_zero(workspace->scratch_attention_a);
    mat_zero(workspace->scratch_attention_b);
    for (b = 0; b < batch; ++b) {
        for (h = 0; h < n_heads; ++h) {
            const int head_base = (b * n_heads + h) * sequence;
            for (i = 0; i < sequence; ++i) {
                const int packed_row = b * sequence + i;
                const int head_row = head_base + i;
                const f32* probabilities = layer->attention_probs.data +
                                           (size_t)head_row * (size_t)sequence;
                const f32* drow = dout.data + (size_t)packed_row * (size_t)d +
                                  (size_t)h * (size_t)head_dim;
                double softmax_dot = 0.0;

                for (j = 0; j <= i; ++j) {
                    const int packed_key_row = b * sequence + j;
                    const int head_key_row = head_base + j;
                    const f32* value = layer->v.data +
                                       (size_t)head_key_row * (size_t)head_dim;
                    f32* dvalue = workspace->scratch_v.data +
                                  (size_t)packed_key_row * (size_t)d +
                                  (size_t)h * (size_t)head_dim;
                    double da = 0.0;
                    for (c = 0; c < head_dim; ++c) {
                        da += (double)drow[c] * (double)value[c];
                        dvalue[c] += probabilities[j] * drow[c];
                    }
                    workspace->scratch_attention_a.data[
                        (size_t)head_row * (size_t)sequence + (size_t)j] = (f32)da;
                    softmax_dot += (double)probabilities[j] * da;
                }
                for (j = 0; j <= i; ++j) {
                    const int packed_key_row = b * sequence + j;
                    const int head_key_row = head_base + j;
                    const double ds = (double)probabilities[j] *
                                      ((double)workspace->scratch_attention_a.data[
                                           (size_t)head_row * (size_t)sequence + (size_t)j] -
                                       softmax_dot) * scale;
                    f32* dq = workspace->scratch_q.data +
                              (size_t)packed_row * (size_t)d +
                              (size_t)h * (size_t)head_dim;
                    f32* dk = workspace->scratch_k.data +
                              (size_t)packed_key_row * (size_t)d +
                              (size_t)h * (size_t)head_dim;
                    const f32* q = layer->q.data +
                                   (size_t)head_row * (size_t)head_dim;
                    const f32* k = layer->k.data +
                                   (size_t)head_key_row * (size_t)head_dim;
                    workspace->scratch_attention_b.data[
                        (size_t)head_row * (size_t)sequence + (size_t)j] = (f32)ds;
                    for (c = 0; c < head_dim; ++c) {
                        dq[c] += (f32)(ds * (double)k[c]);
                        dk[c] += (f32)(ds * (double)q[c]);
                    }
                }
            }
        }
    }
    return all_finite_f32(workspace->scratch_q.data,
                          ml_transformer_mat_elements(workspace->scratch_q)) &&
                   all_finite_f32(workspace->scratch_k.data,
                                  ml_transformer_mat_elements(workspace->scratch_k)) &&
                   all_finite_f32(workspace->scratch_v.data,
                                  ml_transformer_mat_elements(workspace->scratch_v))
               ? ML_STATUS_OK
               : ML_STATUS_INVALID_STATE;
}

static ml_status ml_transformer_add_inplace(mat_t destination, mat_t source) {
    size_t i;

    if (destination.rows != source.rows || destination.cols != source.cols) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    for (i = 0; i < ml_transformer_mat_elements(destination); ++i) {
        destination.data[i] += source.data[i];
    }
    return all_finite_f32(destination.data, ml_transformer_mat_elements(destination))
               ? ML_STATUS_OK
               : ML_STATUS_INVALID_STATE;
}

ml_status ml_transformer_backward(const ml_transformer* model,
                                  const uint8_t* tokens,
                                  size_t token_count,
                                  mat_t dlogits,
                                  ml_transformer_workspace* workspace,
                                  ml_transformer_gradients* gradients) {
    ml_transformer* g;
    size_t rows;
    int layer_index;
    size_t row;
    int c;
    ml_status status;

    if (!ml_transformer_gradients_is_valid(gradients, model) || tokens == NULL ||
        !ml_transformer_workspace_is_valid(workspace) ||
        memcmp(&model->config, &workspace->config, sizeof(model->config)) != 0 ||
        !ml_transformer_checked_mul((size_t)workspace->batch_size,
                                    (size_t)workspace->sequence_length, &rows) ||
        token_count != rows ||
        !ml_transformer_mat_shape(dlogits, (int)rows, ML_TRANSFORMER_VOCAB_SIZE) ||
        !all_finite_f32(dlogits.data, ml_transformer_mat_elements(dlogits))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = ml_transformer_gradients_zero(gradients);
    if (status != ML_STATUS_OK) return status;
    g = &gradients->values;

    status = ml_transformer_linear_backward(workspace->scratch_hidden_a,
                                            g->w_out,
                                            workspace->final_norm,
                                            model->w_out,
                                            dlogits);
    if (status != ML_STATUS_OK) return status;
    ml_transformer_bias_backward(g->b_out, dlogits);
    status = ml_transformer_layernorm_backward(workspace->scratch_hidden_b,
                                               g->ln_f_gamma, g->ln_f_beta,
                                               workspace->layers[model->config.n_layers - 1].output,
                                               model->ln_f_gamma,
                                               workspace->scratch_hidden_a);
    if (status != ML_STATUS_OK) return status;
    (void)mat_copy(workspace->scratch_hidden_a, workspace->scratch_hidden_b);

    for (layer_index = model->config.n_layers - 1; layer_index >= 0; --layer_index) {
        ml_transformer_layer_workspace* layer = &workspace->layers[layer_index];
        const ml_transformer_block* block = &model->blocks[layer_index];
        ml_transformer_block* gb = &g->blocks[layer_index];
        size_t i;

        (void)mat_copy(workspace->scratch_hidden_b, workspace->scratch_hidden_a);
        status = ml_transformer_linear_backward(workspace->scratch_ff_a, gb->w_2,
                                                layer->ff1, block->w_2,
                                                workspace->scratch_hidden_a);
        if (status != ML_STATUS_OK) return status;
        ml_transformer_bias_backward(gb->b_2, workspace->scratch_hidden_a);
        for (i = 0; i < ml_transformer_mat_elements(layer->ff1_pre); ++i) {
            workspace->scratch_ff_b.data[i] = layer->ff1_pre.data[i] > 0.0f
                                                  ? workspace->scratch_ff_a.data[i]
                                                  : 0.0f;
        }
        status = ml_transformer_linear_backward(workspace->scratch_hidden_c, gb->w_1,
                                                layer->ln2, block->w_1,
                                                workspace->scratch_ff_b);
        if (status != ML_STATUS_OK) return status;
        ml_transformer_bias_backward(gb->b_1, workspace->scratch_ff_b);
        status = ml_transformer_layernorm_backward(workspace->scratch_hidden_a,
                                                   gb->ln2_gamma, gb->ln2_beta,
                                                   layer->residual1, block->ln2_gamma,
                                                   workspace->scratch_hidden_c);
        if (status != ML_STATUS_OK ||
            ml_transformer_add_inplace(workspace->scratch_hidden_b,
                                       workspace->scratch_hidden_a) != ML_STATUS_OK) {
            return ML_STATUS_INVALID_STATE;
        }

        status = ml_transformer_merge_heads(workspace->scratch_hidden_a,
                                            layer->attention_output,
                                            workspace->batch_size,
                                            workspace->sequence_length,
                                            model->config.n_heads);
        if (status != ML_STATUS_OK) return status;
        status = ml_transformer_linear_backward(workspace->scratch_hidden_c, gb->w_o,
                                                 workspace->scratch_hidden_a, block->w_o,
                                                 workspace->scratch_hidden_b);
        if (status != ML_STATUS_OK) return status;
        status = ml_transformer_attention_backward(layer, workspace->scratch_hidden_c,
                                                   workspace);
        if (status != ML_STATUS_OK) return status;

        status = ml_transformer_linear_backward(workspace->scratch_hidden_c, gb->w_q,
                                                layer->ln1, block->w_q,
                                                workspace->scratch_q);
        if (status != ML_STATUS_OK) return status;
        status = ml_transformer_linear_backward(workspace->scratch_hidden_a, gb->w_k,
                                                layer->ln1, block->w_k,
                                                workspace->scratch_k);
        if (status != ML_STATUS_OK ||
            ml_transformer_add_inplace(workspace->scratch_hidden_c,
                                       workspace->scratch_hidden_a) != ML_STATUS_OK) {
            return ML_STATUS_INVALID_STATE;
        }
        status = ml_transformer_linear_backward(workspace->scratch_hidden_a, gb->w_v,
                                                layer->ln1, block->w_v,
                                                workspace->scratch_v);
        if (status != ML_STATUS_OK ||
            ml_transformer_add_inplace(workspace->scratch_hidden_c,
                                       workspace->scratch_hidden_a) != ML_STATUS_OK) {
            return ML_STATUS_INVALID_STATE;
        }
        status = ml_transformer_layernorm_backward(workspace->scratch_hidden_a,
                                                   gb->ln1_gamma, gb->ln1_beta,
                                                   layer->input, block->ln1_gamma,
                                                   workspace->scratch_hidden_c);
        if (status != ML_STATUS_OK ||
            ml_transformer_add_inplace(workspace->scratch_hidden_a,
                                       workspace->scratch_hidden_b) != ML_STATUS_OK) {
            return ML_STATUS_INVALID_STATE;
        }
    }

    for (row = 0; row < rows; ++row) {
        const int position = (int)(row % (size_t)workspace->sequence_length);
        f32* token_gradient = g->token_embedding.data +
                              (size_t)tokens[row] * (size_t)model->config.d_model;
        f32* position_gradient = g->pos_embedding.data +
                                 (size_t)position * (size_t)model->config.d_model;
        const f32* hidden_gradient = workspace->scratch_hidden_a.data +
                                     row * (size_t)model->config.d_model;
        for (c = 0; c < model->config.d_model; ++c) {
            token_gradient[c] += hidden_gradient[c];
            position_gradient[c] += hidden_gradient[c];
        }
    }
    return ml_transformer_is_valid(g) ? ML_STATUS_OK : ML_STATUS_INVALID_STATE;
}

/* ---- TR3-F: transactional optimizers ---- */

void ml_transformer_adam_set_empty(ml_transformer_adam_state* state) {
    if (state == NULL) return;
    ml_transformer_gradients_set_empty(&state->first_moment);
    ml_transformer_gradients_set_empty(&state->second_moment);
    state->step = 0u;
}

ml_status ml_transformer_adam_init(ml_transformer_adam_state* state,
                                   const ml_transformer_config* config) {
    ml_status status;

    if (state == NULL) return ML_STATUS_INVALID_ARGUMENT;
    ml_transformer_adam_set_empty(state);
    status = ml_transformer_gradients_init(&state->first_moment, config);
    if (status == ML_STATUS_OK) {
        status = ml_transformer_gradients_init(&state->second_moment, config);
    }
    if (status != ML_STATUS_OK) ml_transformer_adam_free(state);
    return status;
}

int ml_transformer_adam_is_valid(const ml_transformer_adam_state* state,
                                 const ml_transformer* model) {
    return state != NULL && state->step < UINT64_MAX &&
           ml_transformer_gradients_is_valid(&state->first_moment, model) &&
           ml_transformer_gradients_is_valid(&state->second_moment, model);
}

void ml_transformer_adam_free(ml_transformer_adam_state* state) {
    if (state == NULL) return;
    ml_transformer_gradients_free(&state->first_moment);
    ml_transformer_gradients_free(&state->second_moment);
    state->step = 0u;
}

static int ml_transformer_buffer_layout(const ml_transformer* model,
                                        size_t* block_slots,
                                        size_t* slots) {
    return ml_transformer_checked_mul((size_t)model->config.n_layers,
                                      ML_TRANSFORMER_BLOCK_BUFFERS, block_slots) &&
           ml_transformer_checked_add(*block_slots,
                                      2u + ML_TRANSFORMER_TAIL_BUFFERS, slots);
}

static int ml_transformer_mutable_buffer_at(ml_transformer* model,
                                            size_t block_slots,
                                            size_t slot,
                                            f32** data,
                                            size_t* count) {
    const f32* read_only;
    const int ok = ml_transformer_buffer_at(model, block_slots, slot,
                                            &read_only, count);
    *data = (f32*)read_only;
    return ok;
}

ml_status ml_transformer_apply_sgd(ml_transformer* model,
                                   const ml_transformer_gradients* gradients,
                                   f32 learning_rate) {
    size_t block_slots;
    size_t slots;
    size_t slot;

    if (!ml_transformer_gradients_is_valid(gradients, model) ||
        !isfinite((double)learning_rate) || !(learning_rate > 0.0f) ||
        !ml_transformer_buffer_layout(model, &block_slots, &slots)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    for (slot = 0; slot < slots; ++slot) {
        const f32* parameter;
        const f32* gradient;
        size_t count;
        size_t gradient_count;
        size_t i;
        if (!ml_transformer_buffer_at(model, block_slots, slot, &parameter, &count) ||
            !ml_transformer_buffer_at(&gradients->values, block_slots, slot,
                                      &gradient, &gradient_count) ||
            count != gradient_count) return ML_STATUS_INVALID_ARGUMENT;
        for (i = 0; i < count; ++i) {
            const double updated = (double)parameter[i] -
                                   (double)learning_rate * (double)gradient[i];
            if (!isfinite(updated) || fabs(updated) > (double)FLT_MAX) {
                return ML_STATUS_INVALID_STATE;
            }
        }
    }
    for (slot = 0; slot < slots; ++slot) {
        f32* parameter;
        const f32* gradient;
        size_t count;
        size_t gradient_count;
        size_t i;
        (void)ml_transformer_mutable_buffer_at(model, block_slots, slot,
                                               &parameter, &count);
        (void)ml_transformer_buffer_at(&gradients->values, block_slots, slot,
                                       &gradient, &gradient_count);
        for (i = 0; i < count; ++i) parameter[i] -= learning_rate * gradient[i];
    }
    return ML_STATUS_OK;
}

ml_status ml_transformer_apply_adam(ml_transformer* model,
                                    const ml_transformer_gradients* gradients,
                                    ml_transformer_adam_state* state,
                                    f32 learning_rate,
                                    f32 beta1,
                                    f32 beta2,
                                    f32 epsilon) {
    size_t block_slots;
    size_t slots;
    size_t slot;
    const uint64_t next_step = state != NULL ? state->step + 1u : 0u;
    double correction1;
    double correction2;

    if (!ml_transformer_gradients_is_valid(gradients, model) ||
        !ml_transformer_adam_is_valid(state, model) || next_step == 0u ||
        !isfinite((double)learning_rate) || !(learning_rate > 0.0f) ||
        !isfinite((double)beta1) || !(beta1 > 0.0f && beta1 < 1.0f) ||
        !isfinite((double)beta2) || !(beta2 > 0.0f && beta2 < 1.0f) ||
        !isfinite((double)epsilon) || !(epsilon > 0.0f) ||
        !ml_transformer_buffer_layout(model, &block_slots, &slots)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    correction1 = 1.0 - pow((double)beta1, (double)next_step);
    correction2 = 1.0 - pow((double)beta2, (double)next_step);
    for (slot = 0; slot < slots; ++slot) {
        const f32* parameter;
        const f32* gradient;
        const f32* first;
        const f32* second;
        size_t count, other_count;
        size_t i;
        if (!ml_transformer_buffer_at(model, block_slots, slot, &parameter, &count) ||
            !ml_transformer_buffer_at(&gradients->values, block_slots, slot,
                                      &gradient, &other_count) || other_count != count ||
            !ml_transformer_buffer_at(&state->first_moment.values, block_slots, slot,
                                      &first, &other_count) || other_count != count ||
            !ml_transformer_buffer_at(&state->second_moment.values, block_slots, slot,
                                      &second, &other_count) || other_count != count) {
            return ML_STATUS_INVALID_ARGUMENT;
        }
        for (i = 0; i < count; ++i) {
            const double m = (double)beta1 * first[i] +
                             (1.0 - (double)beta1) * gradient[i];
            const double v = (double)beta2 * second[i] +
                             (1.0 - (double)beta2) * gradient[i] * gradient[i];
            const double update = (double)learning_rate * (m / correction1) /
                                  (sqrt(v / correction2) + (double)epsilon);
            const double updated = (double)parameter[i] - update;
            if (!isfinite(m) || !isfinite(v) || !isfinite(updated) ||
                fabs(m) > (double)FLT_MAX || fabs(v) > (double)FLT_MAX ||
                fabs(updated) > (double)FLT_MAX) return ML_STATUS_INVALID_STATE;
        }
    }
    for (slot = 0; slot < slots; ++slot) {
        f32* parameter;
        const f32* gradient;
        f32* first;
        f32* second;
        size_t count, other_count;
        size_t i;
        (void)ml_transformer_mutable_buffer_at(model, block_slots, slot, &parameter, &count);
        (void)ml_transformer_buffer_at(&gradients->values, block_slots, slot,
                                       &gradient, &other_count);
        (void)ml_transformer_mutable_buffer_at(&state->first_moment.values,
                                               block_slots, slot, &first, &other_count);
        (void)ml_transformer_mutable_buffer_at(&state->second_moment.values,
                                               block_slots, slot, &second, &other_count);
        for (i = 0; i < count; ++i) {
            const double m = (double)beta1 * first[i] +
                             (1.0 - (double)beta1) * gradient[i];
            const double v = (double)beta2 * second[i] +
                             (1.0 - (double)beta2) * gradient[i] * gradient[i];
            first[i] = (f32)m;
            second[i] = (f32)v;
            parameter[i] = (f32)((double)parameter[i] -
                           (double)learning_rate * (m / correction1) /
                           (sqrt(v / correction2) + (double)epsilon));
        }
    }
    state->step = next_step;
    return ML_STATUS_OK;
}
