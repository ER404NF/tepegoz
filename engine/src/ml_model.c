#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "ml_model.h"

#include <float.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#include <fcntl.h>
#endif

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t ctx;
    int32_t d_embed;
    int32_t h_dim;
} ml_ckpt_header;

typedef struct {
    const void* data;
    size_t bytes;
} ml_memory_range;

static int ml_memory_ranges_overlap(ml_memory_range a, ml_memory_range b) {
    const uintptr_t a_addr = (uintptr_t)a.data;
    const uintptr_t b_addr = (uintptr_t)b.data;

    if (a_addr <= b_addr) {
        return b_addr - a_addr < a.bytes;
    }

    return a_addr - b_addr < b.bytes;
}

static int ml_optimizer_storage_is_disjoint(const ml_model* model,
                                            const ml_model_gradients* grad,
                                            const ml_adam_state* adam);
static int ml_backward_storage_is_disjoint(const ml_model* model,
                                           const ml_model_activations* act,
                                           const ml_model_gradients* grad,
                                           const f32* out_loss);
static int ml_forward_storage_is_disjoint(const ml_model* model,
                                          const uint8_t* context_bytes,
                                          const ml_model_activations* act);

static FILE* ml_checkpoint_open_temp(const char* path, char** out_path) {
    const size_t suffix_capacity = 32u;
    const size_t path_len = strlen(path);
    char* temp_path;
    unsigned attempt;

    *out_path = NULL;
    if (path_len > SIZE_MAX - suffix_capacity) {
        return NULL;
    }

    temp_path = (char*)malloc(path_len + suffix_capacity);
    if (temp_path == NULL) {
        return NULL;
    }

    memcpy(temp_path, path, path_len);
    /* Exclusivity, not the name, establishes ownership. A collision belongs
     * to someone else and is never truncated or removed by this call. */
    for (attempt = 0; attempt < 128u; ++attempt) {
        FILE* file;
        (void)snprintf(temp_path + path_len, suffix_capacity, ".tmp.%u", attempt);
#ifdef _WIN32
        {
            HANDLE handle = CreateFileA(temp_path, GENERIC_WRITE, 0, NULL,
                                        CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
            int descriptor;
            if (handle == INVALID_HANDLE_VALUE) {
                const DWORD error = GetLastError();
                if (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS) {
                    continue;
                }
                break;
            }
            descriptor = _open_osfhandle((intptr_t)handle, _O_WRONLY | _O_BINARY);
            if (descriptor == -1) {
                CloseHandle(handle);
                remove(temp_path);
                break;
            }
            file = _fdopen(descriptor, "wb");
            if (file == NULL) {
                _close(descriptor);
                remove(temp_path);
                break;
            }
        }
#else
        file = fopen(temp_path, "wbx"); /* C11 exclusive creation. */
        if (file == NULL) {
            if (errno == EEXIST) {
                continue;
            }
            break;
        }
#endif
        *out_path = temp_path;
        return file;
    }
    free(temp_path);
    return NULL;
}

static int ml_checkpoint_replace_file(const char* temp_path, const char* path) {
#ifdef _WIN32
    unsigned attempt;
    for (attempt = 0; attempt < 16u; ++attempt) {
        DWORD error;
        if (MoveFileExA(temp_path, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return 1;
        }
        error = GetLastError();
        if ((error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION) || attempt == 15u) {
            return 0;
        }
        /* Concurrent replacement can briefly deny destination access. Keep
         * our closed staging file intact while the other writer finishes. */
        Sleep(1);
    }
    return 0;
#else
    char* parent;
    char* slash;
    int fd;
    int ok;
    if (rename(temp_path, path) != 0) return 0;
    parent = (char*)malloc(strlen(path) + 2u);
    if (parent == NULL) return 0;
    strcpy(parent, path);
    slash = strrchr(parent, '/');
    if (slash == NULL) strcpy(parent, ".");
    else if (slash == parent) slash[1] = '\0';
    else *slash = '\0';
    fd = open(parent, O_RDONLY);
    free(parent);
    if (fd < 0) return 0;
    ok = fsync(fd) == 0;
    if (close(fd) != 0) ok = 0;
    return ok;
#endif
}

void ml_model_set_empty(ml_model* model) {
    if (model == NULL) {
        return;
    }

    model->ctx = 0;
    model->d_embed = 0;
    model->h_dim = 0;

    model->embedding.data = NULL;
    model->embedding.rows = 0;
    model->embedding.cols = 0;

    model->w1.data = NULL;
    model->w1.rows = 0;
    model->w1.cols = 0;

    model->b1 = NULL;

    model->w2.data = NULL;
    model->w2.rows = 0;
    model->w2.cols = 0;

    model->b2 = NULL;
}

static int ml_model_is_empty_state(const ml_model* model) {
    if (model == NULL) {
        return 0;
    }

    return model->ctx == 0 && model->d_embed == 0 && model->h_dim == 0 &&
           model->embedding.data == NULL && model->embedding.rows == 0 && model->embedding.cols == 0 &&
           model->w1.data == NULL && model->w1.rows == 0 && model->w1.cols == 0 &&
           model->b1 == NULL &&
           model->w2.data == NULL && model->w2.rows == 0 && model->w2.cols == 0 &&
           model->b2 == NULL;
}

static ml_status init_layer_uniform(mat_t m, ml_rng* rng, int fan_in) {
    const f32 scale = 1.0f / sqrtf((f32)fan_in);

    return mat_fill_uniform_random(m, rng, -scale, scale);
}

ml_status ml_model_init(ml_model* model, int ctx, int d_embed, int h_dim, ml_rng* rng) {
    if (model == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (rng != NULL &&
        ml_memory_ranges_overlap((ml_memory_range){ model, sizeof(*model) },
                                 (ml_memory_range){ rng, sizeof(*rng) })) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    /* First-initialization contract: discard no owned storage. */
    ml_model_set_empty(model);

    if (rng == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (ctx <= 0 || d_embed <= 0 || h_dim <= 0 || ctx > INT_MAX / d_embed) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    model->ctx = ctx;
    model->d_embed = d_embed;
    model->h_dim = h_dim;

    model->embedding = mat_alloc(ML_MODEL_VOCAB_SIZE, d_embed);
    model->w1 = mat_alloc(ctx * d_embed, h_dim);
    model->b1 = (f32*)calloc((size_t)h_dim, sizeof(f32));
    model->w2 = mat_alloc(h_dim, ML_MODEL_VOCAB_SIZE);
    model->b2 = (f32*)calloc((size_t)ML_MODEL_VOCAB_SIZE, sizeof(f32));

    if (model->embedding.data == NULL || model->w1.data == NULL || model->b1 == NULL ||
        model->w2.data == NULL || model->b2 == NULL) {
        ml_model_free(model);
        return ML_STATUS_ERROR;
    }

    /*
     * Embedding rows are not matmul inputs in the fan-in sense a weight
     * matrix is; a small fixed range is the standard convention.
     */
    if (mat_fill_uniform_random(model->embedding, rng, -0.1f, 0.1f) != ML_STATUS_OK) {
        ml_model_free(model);
        return ML_STATUS_ERROR;
    }

    if (init_layer_uniform(model->w1, rng, ctx * d_embed) != ML_STATUS_OK) {
        ml_model_free(model);
        return ML_STATUS_ERROR;
    }

    if (init_layer_uniform(model->w2, rng, h_dim) != ML_STATUS_OK) {
        ml_model_free(model);
        return ML_STATUS_ERROR;
    }

    /* b1/b2 already zeroed by calloc. */

    return ML_STATUS_OK;
}

void ml_model_free(ml_model* model) {
    if (model == NULL) {
        return;
    }

    mat_free(&model->embedding);
    mat_free(&model->w1);
    free(model->b1);
    mat_free(&model->w2);
    free(model->b2);

    ml_model_set_empty(model);
}

void ml_model_activations_set_empty(ml_model_activations* act) {
    if (act == NULL) {
        return;
    }

    act->embed_out.data = NULL;
    act->embed_out.rows = 0;
    act->embed_out.cols = 0;

    act->x_concat.data = NULL;
    act->x_concat.rows = 0;
    act->x_concat.cols = 0;

    act->h.data = NULL;
    act->h.rows = 0;
    act->h.cols = 0;

    act->logits.data = NULL;
    act->logits.rows = 0;
    act->logits.cols = 0;

    act->batch = 0;
}

ml_status ml_model_activations_alloc(ml_model_activations* act, const ml_model* model, int batch) {
    if (act == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (model != NULL &&
        ml_memory_ranges_overlap((ml_memory_range){ act, sizeof(*act) },
                                 (ml_memory_range){ model, sizeof(*model) })) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ml_model_activations_set_empty(act);

    if (!ml_model_is_valid(model) || batch <= 0 || batch > INT_MAX / model->ctx) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    act->batch = batch;
    act->embed_out = mat_alloc(batch * model->ctx, model->d_embed);
    act->h = mat_alloc(batch, model->h_dim);
    act->logits = mat_alloc(batch, ML_MODEL_VOCAB_SIZE);

    if (act->embed_out.data == NULL || act->h.data == NULL || act->logits.data == NULL) {
        ml_model_activations_free(act);
        return ML_STATUS_ERROR;
    }

    /* x_concat is a reinterpretation of embed_out's buffer, not a
     * separate allocation: same total element count, same row-major
     * flat layout, just relabeled as (batch x ctx*d_embed). */
    act->x_concat.data = act->embed_out.data;
    act->x_concat.rows = batch;
    act->x_concat.cols = model->ctx * model->d_embed;

    return ML_STATUS_OK;
}

void ml_model_activations_free(ml_model_activations* act) {
    if (act == NULL) {
        return;
    }

    mat_free(&act->embed_out);
    mat_free(&act->h);
    mat_free(&act->logits);

    ml_model_activations_set_empty(act);
}

static ml_status ml_model_forward_compute(const ml_model* model,
                                          const uint8_t* context_bytes,
                                          ml_model_activations* act) {
    if (!ml_model_is_valid(model) || context_bytes == NULL || act == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (act->batch <= 0 || act->batch > INT_MAX / model->ctx ||
        act->embed_out.rows != act->batch * model->ctx || act->embed_out.cols != model->d_embed ||
        act->x_concat.rows != act->batch || act->x_concat.cols != model->ctx * model->d_embed ||
        act->x_concat.data != act->embed_out.data ||
        act->h.rows != act->batch || act->h.cols != model->h_dim ||
        act->logits.rows != act->batch || act->logits.cols != ML_MODEL_VOCAB_SIZE) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (mat_embedding_lookup(act->embed_out, model->embedding, context_bytes,
                             (size_t)act->batch * (size_t)model->ctx) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (mat_matmul(act->h, act->x_concat, model->w1) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (mat_add_bias_rowwise(act->h, model->b1) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    mat_relu_inplace(act->h);

    if (mat_matmul(act->logits, act->h, model->w2) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (mat_add_bias_rowwise(act->logits, model->b2) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

ml_status ml_model_forward(const ml_model* model,
                           const uint8_t* context_bytes,
                           ml_model_activations* act) {
    ml_model_activations staged_act;
    ml_status status;

    if (!ml_model_is_valid(model) || context_bytes == NULL || act == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (act->batch <= 0 || act->batch > INT_MAX / model->ctx ||
        act->embed_out.rows != act->batch * model->ctx || act->embed_out.cols != model->d_embed ||
        act->x_concat.rows != act->batch || act->x_concat.cols != model->ctx * model->d_embed ||
        act->x_concat.data != act->embed_out.data ||
        act->h.rows != act->batch || act->h.cols != model->h_dim ||
        act->logits.rows != act->batch || act->logits.cols != ML_MODEL_VOCAB_SIZE) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_forward_storage_is_disjoint(model, context_bytes, act)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (ml_model_activations_alloc(&staged_act, model, act->batch) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    status = ml_model_forward_compute(model, context_bytes, &staged_act);
    if (status == ML_STATUS_OK) {
        memcpy(act->embed_out.data, staged_act.embed_out.data,
               (size_t)act->embed_out.rows * (size_t)act->embed_out.cols * sizeof(f32));
        memcpy(act->h.data, staged_act.h.data,
               (size_t)act->h.rows * (size_t)act->h.cols * sizeof(f32));
        memcpy(act->logits.data, staged_act.logits.data,
               (size_t)act->logits.rows * (size_t)act->logits.cols * sizeof(f32));
    }

    ml_model_activations_free(&staged_act);
    return status;
}

void ml_model_gradients_set_empty(ml_model_gradients* grad) {
    if (grad == NULL) {
        return;
    }

    grad->d_embedding.data = NULL;
    grad->d_embedding.rows = 0;
    grad->d_embedding.cols = 0;

    grad->d_w1.data = NULL;
    grad->d_w1.rows = 0;
    grad->d_w1.cols = 0;

    grad->d_b1 = NULL;

    grad->d_w2.data = NULL;
    grad->d_w2.rows = 0;
    grad->d_w2.cols = 0;

    grad->d_b2 = NULL;
}

ml_status ml_model_gradients_alloc(ml_model_gradients* grad, const ml_model* model) {
    if (grad == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (model != NULL &&
        ml_memory_ranges_overlap((ml_memory_range){ grad, sizeof(*grad) },
                                 (ml_memory_range){ model, sizeof(*model) })) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ml_model_gradients_set_empty(grad);

    if (!ml_model_is_valid(model)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    grad->d_embedding = mat_alloc(model->embedding.rows, model->embedding.cols);
    grad->d_w1 = mat_alloc(model->w1.rows, model->w1.cols);
    grad->d_b1 = (f32*)calloc((size_t)model->h_dim, sizeof(f32));
    grad->d_w2 = mat_alloc(model->w2.rows, model->w2.cols);
    grad->d_b2 = (f32*)calloc((size_t)ML_MODEL_VOCAB_SIZE, sizeof(f32));

    if (grad->d_embedding.data == NULL || grad->d_w1.data == NULL || grad->d_b1 == NULL ||
        grad->d_w2.data == NULL || grad->d_b2 == NULL) {
        ml_model_gradients_free(grad);
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

void ml_model_gradients_zero(ml_model_gradients* grad) {
    int i;

    if (grad == NULL) {
        return;
    }

    mat_zero(grad->d_embedding);
    mat_zero(grad->d_w1);
    mat_zero(grad->d_w2);

    if (grad->d_b1 != NULL) {
        for (i = 0; i < grad->d_w1.cols; ++i) {
            grad->d_b1[i] = 0.0f;
        }
    }

    if (grad->d_b2 != NULL) {
        for (i = 0; i < ML_MODEL_VOCAB_SIZE; ++i) {
            grad->d_b2[i] = 0.0f;
        }
    }
}

void ml_model_gradients_free(ml_model_gradients* grad) {
    if (grad == NULL) {
        return;
    }

    mat_free(&grad->d_embedding);
    mat_free(&grad->d_w1);
    free(grad->d_b1);
    mat_free(&grad->d_w2);
    free(grad->d_b2);

    ml_model_gradients_set_empty(grad);
}

int ml_model_gradients_is_valid(const ml_model_gradients* grad, const ml_model* model) {
    if (grad == NULL || !ml_model_is_valid(model)) {
        return 0;
    }

    if (grad->d_embedding.data == NULL ||
        grad->d_embedding.rows != model->embedding.rows ||
        grad->d_embedding.cols != model->embedding.cols) {
        return 0;
    }

    if (grad->d_w1.data == NULL ||
        grad->d_w1.rows != model->w1.rows ||
        grad->d_w1.cols != model->w1.cols) {
        return 0;
    }

    if (grad->d_b1 == NULL) {
        return 0;
    }

    if (grad->d_w2.data == NULL ||
        grad->d_w2.rows != model->w2.rows ||
        grad->d_w2.cols != model->w2.cols) {
        return 0;
    }

    if (grad->d_b2 == NULL) {
        return 0;
    }

    return ml_optimizer_storage_is_disjoint(model, grad, NULL);
}

static int ml_model_parameters_are_finite(const ml_model* model) {
    return all_finite_f32(model->embedding.data,
                          (size_t)model->embedding.rows * (size_t)model->embedding.cols) &&
           all_finite_f32(model->w1.data,
                          (size_t)model->w1.rows * (size_t)model->w1.cols) &&
           all_finite_f32(model->b1, (size_t)model->h_dim) &&
           all_finite_f32(model->w2.data,
                          (size_t)model->w2.rows * (size_t)model->w2.cols) &&
           all_finite_f32(model->b2, (size_t)ML_MODEL_VOCAB_SIZE);
}

static int ml_model_gradients_are_finite(const ml_model_gradients* grad, const ml_model* model) {
    return all_finite_f32(grad->d_embedding.data,
                          (size_t)model->embedding.rows * (size_t)model->embedding.cols) &&
           all_finite_f32(grad->d_w1.data,
                          (size_t)model->w1.rows * (size_t)model->w1.cols) &&
           all_finite_f32(grad->d_b1, (size_t)model->h_dim) &&
           all_finite_f32(grad->d_w2.data,
                          (size_t)model->w2.rows * (size_t)model->w2.cols) &&
           all_finite_f32(grad->d_b2, (size_t)ML_MODEL_VOCAB_SIZE);
}

static ml_status ml_model_backward_compute(const ml_model* model,
                                           ml_model_activations* act,
                                           const uint8_t* context_bytes,
                                           const uint8_t* targets,
                                           ml_model_gradients* grad,
                                           f32* out_loss) {
    mat_t dlogits;
    mat_t w2_t;
    mat_t dh;
    mat_t h_t;
    mat_t dh_pre;
    mat_t x_concat_t;
    mat_t w1_t;
    mat_t dx_concat;
    mat_t dx_embed_view;
    ml_status status;

    if (!ml_model_is_valid(model) || act == NULL || context_bytes == NULL ||
        targets == NULL || !ml_model_gradients_is_valid(grad, model) || out_loss == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (act->batch <= 0 || act->batch > INT_MAX / model->ctx ||
        act->embed_out.rows != act->batch * model->ctx || act->embed_out.cols != model->d_embed ||
        act->x_concat.rows != act->batch || act->x_concat.cols != model->ctx * model->d_embed ||
        act->x_concat.data != act->embed_out.data ||
        act->h.rows != act->batch || act->h.cols != model->h_dim ||
        act->logits.rows != act->batch || act->logits.cols != ML_MODEL_VOCAB_SIZE) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    /* act->logits becomes probs in place. */
    if (mat_softmax_rowwise_inplace(act->logits) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (mat_cross_entropy_loss_from_probs(act->logits, targets, (size_t)act->batch, out_loss) !=
        ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    dlogits = mat_alloc(act->batch, ML_MODEL_VOCAB_SIZE);
    if (dlogits.data == NULL) {
        return ML_STATUS_ERROR;
    }

    if (mat_softmax_cross_entropy_backward(act->logits, targets, (size_t)act->batch, dlogits) !=
        ML_STATUS_OK) {
        mat_free(&dlogits);
        return ML_STATUS_ERROR;
    }

    /* d_w2 = h^T . dlogits, db2 = colsum(dlogits), dh = dlogits . w2^T */
    h_t = mat_alloc(model->h_dim, act->batch);
    w2_t = mat_alloc(ML_MODEL_VOCAB_SIZE, model->h_dim);
    if (h_t.data == NULL || w2_t.data == NULL) {
        mat_free(&dlogits);
        mat_free(&h_t);
        mat_free(&w2_t);
        return ML_STATUS_ERROR;
    }

    status = mat_transpose(h_t, act->h);
    status = (status == ML_STATUS_OK) ? mat_matmul(grad->d_w2, h_t, dlogits) : status;
    status = (status == ML_STATUS_OK) ? mat_bias_grad_rowwise(dlogits, grad->d_b2) : status;
    status = (status == ML_STATUS_OK) ? mat_transpose(w2_t, model->w2) : status;

    dh = mat_alloc(act->batch, model->h_dim);
    if (dh.data == NULL) {
        status = ML_STATUS_ERROR;
    }
    status = (status == ML_STATUS_OK) ? mat_matmul(dh, dlogits, w2_t) : status;

    mat_free(&dlogits);
    mat_free(&h_t);
    mat_free(&w2_t);

    if (status != ML_STATUS_OK) {
        mat_free(&dh);
        return ML_STATUS_ERROR;
    }

    /* dh_pre = relu_backward(h, dh) */
    dh_pre = mat_alloc(act->batch, model->h_dim);
    if (dh_pre.data == NULL) {
        mat_free(&dh);
        return ML_STATUS_ERROR;
    }

    status = mat_relu_backward(dh_pre, act->h, dh);
    mat_free(&dh);

    if (status != ML_STATUS_OK) {
        mat_free(&dh_pre);
        return ML_STATUS_ERROR;
    }

    /* d_w1 = x_concat^T . dh_pre, db1 = colsum(dh_pre), dx_concat = dh_pre . w1^T */
    x_concat_t = mat_alloc(model->ctx * model->d_embed, act->batch);
    w1_t = mat_alloc(model->h_dim, model->ctx * model->d_embed);
    if (x_concat_t.data == NULL || w1_t.data == NULL) {
        mat_free(&dh_pre);
        mat_free(&x_concat_t);
        mat_free(&w1_t);
        return ML_STATUS_ERROR;
    }

    status = mat_transpose(x_concat_t, act->x_concat);
    status = (status == ML_STATUS_OK) ? mat_matmul(grad->d_w1, x_concat_t, dh_pre) : status;
    status = (status == ML_STATUS_OK) ? mat_bias_grad_rowwise(dh_pre, grad->d_b1) : status;
    status = (status == ML_STATUS_OK) ? mat_transpose(w1_t, model->w1) : status;

    dx_concat = mat_alloc(act->batch, model->ctx * model->d_embed);
    if (dx_concat.data == NULL) {
        status = ML_STATUS_ERROR;
    }
    status = (status == ML_STATUS_OK) ? mat_matmul(dx_concat, dh_pre, w1_t) : status;

    mat_free(&dh_pre);
    mat_free(&x_concat_t);
    mat_free(&w1_t);

    if (status != ML_STATUS_OK) {
        mat_free(&dx_concat);
        return ML_STATUS_ERROR;
    }

    /* d_embedding: zero then scatter-add, since mat_embedding_backward
     * only knows how to accumulate. dx_concat's buffer is reinterpreted
     * as (batch*ctx x d_embed), the same free relabeling used in forward. */
    mat_zero(grad->d_embedding);

    dx_embed_view.data = dx_concat.data;
    dx_embed_view.rows = act->batch * model->ctx;
    dx_embed_view.cols = model->d_embed;

    status = mat_embedding_backward(grad->d_embedding, context_bytes,
                                    (size_t)act->batch * (size_t)model->ctx, dx_embed_view);

    mat_free(&dx_concat);

    if (status != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

ml_status ml_model_backward(const ml_model* model,
                            ml_model_activations* act,
                            const uint8_t* context_bytes,
                            const uint8_t* targets,
                            ml_model_gradients* grad,
                            f32* out_loss) {
    ml_model_activations staged_act;
    ml_model_gradients staged_grad;
    mat_t staged_logits;
    f32 staged_loss = 0.0f;
    ml_status status;

    if (!ml_model_is_valid(model) || act == NULL || context_bytes == NULL ||
        targets == NULL || !ml_model_gradients_is_valid(grad, model) || out_loss == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (act->batch <= 0 || act->batch > INT_MAX / model->ctx ||
        act->embed_out.rows != act->batch * model->ctx || act->embed_out.cols != model->d_embed ||
        act->x_concat.rows != act->batch || act->x_concat.cols != model->ctx * model->d_embed ||
        act->x_concat.data != act->embed_out.data ||
        act->h.rows != act->batch || act->h.cols != model->h_dim ||
        act->logits.rows != act->batch || act->logits.cols != ML_MODEL_VOCAB_SIZE) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_backward_storage_is_disjoint(model, act, grad, out_loss)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    staged_logits = mat_alloc(act->batch, ML_MODEL_VOCAB_SIZE);
    if (staged_logits.data == NULL) {
        return ML_STATUS_ERROR;
    }

    if (ml_model_gradients_alloc(&staged_grad, model) != ML_STATUS_OK) {
        mat_free(&staged_logits);
        return ML_STATUS_ERROR;
    }

    status = mat_copy(staged_logits, act->logits);
    if (status == ML_STATUS_OK) {
        staged_act = *act;
        staged_act.logits = staged_logits;
        status = ml_model_backward_compute(model, &staged_act, context_bytes, targets,
                                           &staged_grad, &staged_loss);
    }

    if (status == ML_STATUS_OK) {
        memcpy(act->logits.data, staged_logits.data,
               (size_t)staged_logits.rows * (size_t)staged_logits.cols * sizeof(f32));
        memcpy(grad->d_embedding.data, staged_grad.d_embedding.data,
               (size_t)staged_grad.d_embedding.rows *
                   (size_t)staged_grad.d_embedding.cols * sizeof(f32));
        memcpy(grad->d_w1.data, staged_grad.d_w1.data,
               (size_t)staged_grad.d_w1.rows * (size_t)staged_grad.d_w1.cols * sizeof(f32));
        memcpy(grad->d_b1, staged_grad.d_b1, (size_t)model->h_dim * sizeof(f32));
        memcpy(grad->d_w2.data, staged_grad.d_w2.data,
               (size_t)staged_grad.d_w2.rows * (size_t)staged_grad.d_w2.cols * sizeof(f32));
        memcpy(grad->d_b2, staged_grad.d_b2, (size_t)ML_MODEL_VOCAB_SIZE * sizeof(f32));
        *out_loss = staged_loss;
    }

    ml_model_gradients_free(&staged_grad);
    mat_free(&staged_logits);
    return status;
}

static int ml_backward_storage_is_disjoint(const ml_model* model,
                                           const ml_model_activations* act,
                                           const ml_model_gradients* grad,
                                           const f32* out_loss) {
    ml_memory_range ranges[14];
    size_t count = 0u;
    size_t i;
    size_t j;
    const size_t embedding_bytes =
        (size_t)model->embedding.rows * (size_t)model->embedding.cols * sizeof(f32);
    const size_t w1_bytes =
        (size_t)model->w1.rows * (size_t)model->w1.cols * sizeof(f32);
    const size_t b1_bytes = (size_t)model->h_dim * sizeof(f32);
    const size_t w2_bytes =
        (size_t)model->w2.rows * (size_t)model->w2.cols * sizeof(f32);
    const size_t b2_bytes = (size_t)ML_MODEL_VOCAB_SIZE * sizeof(f32);
    const size_t embed_out_bytes =
        (size_t)act->embed_out.rows * (size_t)act->embed_out.cols * sizeof(f32);
    const size_t h_bytes = (size_t)act->h.rows * (size_t)act->h.cols * sizeof(f32);
    const size_t logits_bytes =
        (size_t)act->logits.rows * (size_t)act->logits.cols * sizeof(f32);

#define ML_APPEND_RANGE(pointer_value, byte_count) \
    do { \
        ranges[count].data = (pointer_value); \
        ranges[count].bytes = (byte_count); \
        count += 1u; \
    } while (0)

    ML_APPEND_RANGE(model->embedding.data, embedding_bytes);
    ML_APPEND_RANGE(model->w1.data, w1_bytes);
    ML_APPEND_RANGE(model->b1, b1_bytes);
    ML_APPEND_RANGE(model->w2.data, w2_bytes);
    ML_APPEND_RANGE(model->b2, b2_bytes);
    ML_APPEND_RANGE(act->embed_out.data, embed_out_bytes);
    ML_APPEND_RANGE(act->h.data, h_bytes);
    ML_APPEND_RANGE(act->logits.data, logits_bytes);
    ML_APPEND_RANGE(grad->d_embedding.data, embedding_bytes);
    ML_APPEND_RANGE(grad->d_w1.data, w1_bytes);
    ML_APPEND_RANGE(grad->d_b1, b1_bytes);
    ML_APPEND_RANGE(grad->d_w2.data, w2_bytes);
    ML_APPEND_RANGE(grad->d_b2, b2_bytes);
    ML_APPEND_RANGE(out_loss, sizeof(*out_loss));

#undef ML_APPEND_RANGE

    for (i = 0u; i < count; ++i) {
        for (j = i + 1u; j < count; ++j) {
            if (ml_memory_ranges_overlap(ranges[i], ranges[j])) {
                return 0;
            }
        }
    }

    return 1;
}

static int ml_forward_storage_is_disjoint(const ml_model* model,
                                          const uint8_t* context_bytes,
                                          const ml_model_activations* act) {
    ml_memory_range ranges[9];
    size_t count = 0u;
    size_t i;
    size_t j;

#define ML_APPEND_RANGE(pointer_value, byte_count) \
    do { \
        ranges[count].data = (pointer_value); \
        ranges[count].bytes = (byte_count); \
        count += 1u; \
    } while (0)

    ML_APPEND_RANGE(model->embedding.data,
                    (size_t)model->embedding.rows * (size_t)model->embedding.cols * sizeof(f32));
    ML_APPEND_RANGE(model->w1.data,
                    (size_t)model->w1.rows * (size_t)model->w1.cols * sizeof(f32));
    ML_APPEND_RANGE(model->b1, (size_t)model->h_dim * sizeof(f32));
    ML_APPEND_RANGE(model->w2.data,
                    (size_t)model->w2.rows * (size_t)model->w2.cols * sizeof(f32));
    ML_APPEND_RANGE(model->b2, (size_t)ML_MODEL_VOCAB_SIZE * sizeof(f32));
    ML_APPEND_RANGE(context_bytes, (size_t)act->batch * (size_t)model->ctx);
    ML_APPEND_RANGE(act->embed_out.data,
                    (size_t)act->embed_out.rows * (size_t)act->embed_out.cols * sizeof(f32));
    ML_APPEND_RANGE(act->h.data, (size_t)act->h.rows * (size_t)act->h.cols * sizeof(f32));
    ML_APPEND_RANGE(act->logits.data,
                    (size_t)act->logits.rows * (size_t)act->logits.cols * sizeof(f32));

#undef ML_APPEND_RANGE

    for (i = 0u; i < count; ++i) {
        for (j = i + 1u; j < count; ++j) {
            if (ml_memory_ranges_overlap(ranges[i], ranges[j])) {
                return 0;
            }
        }
    }

    return 1;
}

static int ml_optimizer_storage_is_disjoint(const ml_model* model,
                                            const ml_model_gradients* grad,
                                            const ml_adam_state* adam) {
    ml_memory_range ranges[20];
    size_t count = 0u;
    size_t i;
    size_t j;
    const size_t embedding_bytes =
        (size_t)model->embedding.rows * (size_t)model->embedding.cols * sizeof(f32);
    const size_t w1_bytes =
        (size_t)model->w1.rows * (size_t)model->w1.cols * sizeof(f32);
    const size_t b1_bytes = (size_t)model->h_dim * sizeof(f32);
    const size_t w2_bytes =
        (size_t)model->w2.rows * (size_t)model->w2.cols * sizeof(f32);
    const size_t b2_bytes = (size_t)ML_MODEL_VOCAB_SIZE * sizeof(f32);

#define ML_APPEND_RANGE(pointer_value, byte_count) \
    do { \
        ranges[count].data = (pointer_value); \
        ranges[count].bytes = (byte_count); \
        count += 1u; \
    } while (0)

    ML_APPEND_RANGE(model->embedding.data, embedding_bytes);
    ML_APPEND_RANGE(model->w1.data, w1_bytes);
    ML_APPEND_RANGE(model->b1, b1_bytes);
    ML_APPEND_RANGE(model->w2.data, w2_bytes);
    ML_APPEND_RANGE(model->b2, b2_bytes);
    if (grad != NULL) {
        ML_APPEND_RANGE(grad->d_embedding.data, embedding_bytes);
        ML_APPEND_RANGE(grad->d_w1.data, w1_bytes);
        ML_APPEND_RANGE(grad->d_b1, b1_bytes);
        ML_APPEND_RANGE(grad->d_w2.data, w2_bytes);
        ML_APPEND_RANGE(grad->d_b2, b2_bytes);
    }

    if (adam != NULL) {
        ML_APPEND_RANGE(adam->m_embedding.data, embedding_bytes);
        ML_APPEND_RANGE(adam->v_embedding.data, embedding_bytes);
        ML_APPEND_RANGE(adam->m_w1.data, w1_bytes);
        ML_APPEND_RANGE(adam->v_w1.data, w1_bytes);
        ML_APPEND_RANGE(adam->m_b1, b1_bytes);
        ML_APPEND_RANGE(adam->v_b1, b1_bytes);
        ML_APPEND_RANGE(adam->m_w2.data, w2_bytes);
        ML_APPEND_RANGE(adam->v_w2.data, w2_bytes);
        ML_APPEND_RANGE(adam->m_b2, b2_bytes);
        ML_APPEND_RANGE(adam->v_b2, b2_bytes);
    }

#undef ML_APPEND_RANGE

    for (i = 0u; i < count; ++i) {
        for (j = i + 1u; j < count; ++j) {
            if (ml_memory_ranges_overlap(ranges[i], ranges[j])) {
                return 0;
            }
        }
    }

    return 1;
}

static int sgd_update_array_is_finite(const f32* param,
                                      const f32* grad,
                                      size_t n,
                                      f32 lr) {
    size_t i;

    for (i = 0; i < n; ++i) {
        const double updated = (double)param[i] - (double)lr * (double)grad[i];

        if (!isfinite(updated) || updated > (double)FLT_MAX || updated < -(double)FLT_MAX) {
            return 0;
        }
    }

    return 1;
}

static void apply_bias_update(f32* b, const f32* db, int n, f32 lr) {
    int i;

    for (i = 0; i < n; ++i) {
        b[i] = (f32)((double)b[i] - (double)lr * (double)db[i]);
    }
}

ml_status ml_model_apply_gradients(ml_model* model, const ml_model_gradients* grad, f32 lr) {
    if (!ml_model_is_valid(model) || !ml_model_gradients_is_valid(grad, model) ||
        !isfinite((double)lr) || !(lr > 0.0f)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_optimizer_storage_is_disjoint(model, grad, NULL)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_model_parameters_are_finite(model) || !ml_model_gradients_are_finite(grad, model)) {
        return ML_STATUS_INVALID_STATE;
    }

    if (!sgd_update_array_is_finite(model->embedding.data, grad->d_embedding.data,
                                    (size_t)model->embedding.rows * (size_t)model->embedding.cols, lr) ||
        !sgd_update_array_is_finite(model->w1.data, grad->d_w1.data,
                                    (size_t)model->w1.rows * (size_t)model->w1.cols, lr) ||
        !sgd_update_array_is_finite(model->b1, grad->d_b1, (size_t)model->h_dim, lr) ||
        !sgd_update_array_is_finite(model->w2.data, grad->d_w2.data,
                                    (size_t)model->w2.rows * (size_t)model->w2.cols, lr) ||
        !sgd_update_array_is_finite(model->b2, grad->d_b2,
                                    (size_t)ML_MODEL_VOCAB_SIZE, lr)) {
        return ML_STATUS_INVALID_STATE;
    }

    if (mat_axpy_inplace(model->embedding, -lr, grad->d_embedding) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (mat_axpy_inplace(model->w1, -lr, grad->d_w1) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    if (mat_axpy_inplace(model->w2, -lr, grad->d_w2) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    apply_bias_update(model->b1, grad->d_b1, model->h_dim, lr);
    apply_bias_update(model->b2, grad->d_b2, ML_MODEL_VOCAB_SIZE, lr);

    return ML_STATUS_OK;
}

void ml_adam_state_set_empty(ml_adam_state* adam) {
    if (adam == NULL) {
        return;
    }

    adam->m_embedding.data = NULL;
    adam->m_embedding.rows = 0;
    adam->m_embedding.cols = 0;

    adam->v_embedding.data = NULL;
    adam->v_embedding.rows = 0;
    adam->v_embedding.cols = 0;

    adam->m_w1.data = NULL;
    adam->m_w1.rows = 0;
    adam->m_w1.cols = 0;

    adam->v_w1.data = NULL;
    adam->v_w1.rows = 0;
    adam->v_w1.cols = 0;

    adam->m_b1 = NULL;
    adam->v_b1 = NULL;

    adam->m_w2.data = NULL;
    adam->m_w2.rows = 0;
    adam->m_w2.cols = 0;

    adam->v_w2.data = NULL;
    adam->v_w2.rows = 0;
    adam->v_w2.cols = 0;

    adam->m_b2 = NULL;
    adam->v_b2 = NULL;

    adam->step = 0;
}

ml_status ml_adam_state_alloc(ml_adam_state* adam, const ml_model* model) {
    if (adam == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (model != NULL &&
        ml_memory_ranges_overlap((ml_memory_range){ adam, sizeof(*adam) },
                                 (ml_memory_range){ model, sizeof(*model) })) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    ml_adam_state_set_empty(adam);

    if (!ml_model_is_valid(model)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    adam->m_embedding = mat_alloc(model->embedding.rows, model->embedding.cols);
    adam->v_embedding = mat_alloc(model->embedding.rows, model->embedding.cols);
    adam->m_w1 = mat_alloc(model->w1.rows, model->w1.cols);
    adam->v_w1 = mat_alloc(model->w1.rows, model->w1.cols);
    adam->m_b1 = (f32*)calloc((size_t)model->h_dim, sizeof(f32));
    adam->v_b1 = (f32*)calloc((size_t)model->h_dim, sizeof(f32));
    adam->m_w2 = mat_alloc(model->w2.rows, model->w2.cols);
    adam->v_w2 = mat_alloc(model->w2.rows, model->w2.cols);
    adam->m_b2 = (f32*)calloc((size_t)ML_MODEL_VOCAB_SIZE, sizeof(f32));
    adam->v_b2 = (f32*)calloc((size_t)ML_MODEL_VOCAB_SIZE, sizeof(f32));

    if (adam->m_embedding.data == NULL || adam->v_embedding.data == NULL ||
        adam->m_w1.data == NULL || adam->v_w1.data == NULL ||
        adam->m_b1 == NULL || adam->v_b1 == NULL ||
        adam->m_w2.data == NULL || adam->v_w2.data == NULL ||
        adam->m_b2 == NULL || adam->v_b2 == NULL) {
        ml_adam_state_free(adam);
        return ML_STATUS_ERROR;
    }

    adam->step = 0;

    return ML_STATUS_OK;
}

void ml_adam_state_free(ml_adam_state* adam) {
    if (adam == NULL) {
        return;
    }

    mat_free(&adam->m_embedding);
    mat_free(&adam->v_embedding);
    mat_free(&adam->m_w1);
    mat_free(&adam->v_w1);
    free(adam->m_b1);
    free(adam->v_b1);
    mat_free(&adam->m_w2);
    mat_free(&adam->v_w2);
    free(adam->m_b2);
    free(adam->v_b2);

    ml_adam_state_set_empty(adam);
}

int ml_adam_state_is_valid(const ml_adam_state* adam, const ml_model* model) {
    if (adam == NULL || !ml_model_is_valid(model)) {
        return 0;
    }

    if (adam->m_embedding.data == NULL || adam->v_embedding.data == NULL ||
        adam->m_embedding.rows != model->embedding.rows ||
        adam->m_embedding.cols != model->embedding.cols ||
        adam->v_embedding.rows != model->embedding.rows ||
        adam->v_embedding.cols != model->embedding.cols) {
        return 0;
    }

    if (adam->m_w1.data == NULL || adam->v_w1.data == NULL ||
        adam->m_w1.rows != model->w1.rows || adam->m_w1.cols != model->w1.cols ||
        adam->v_w1.rows != model->w1.rows || adam->v_w1.cols != model->w1.cols) {
        return 0;
    }

    if (adam->m_b1 == NULL || adam->v_b1 == NULL) {
        return 0;
    }

    if (adam->m_w2.data == NULL || adam->v_w2.data == NULL ||
        adam->m_w2.rows != model->w2.rows || adam->m_w2.cols != model->w2.cols ||
        adam->v_w2.rows != model->w2.rows || adam->v_w2.cols != model->w2.cols) {
        return 0;
    }

    if (adam->m_b2 == NULL || adam->v_b2 == NULL) {
        return 0;
    }

    return ml_optimizer_storage_is_disjoint(model, NULL, adam);
}

static int ml_adam_state_is_finite(const ml_adam_state* adam, const ml_model* model) {
    return all_finite_f32(adam->m_embedding.data,
                          (size_t)model->embedding.rows * (size_t)model->embedding.cols) &&
           all_finite_f32(adam->v_embedding.data,
                          (size_t)model->embedding.rows * (size_t)model->embedding.cols) &&
           all_finite_f32(adam->m_w1.data,
                          (size_t)model->w1.rows * (size_t)model->w1.cols) &&
           all_finite_f32(adam->v_w1.data,
                          (size_t)model->w1.rows * (size_t)model->w1.cols) &&
           all_finite_f32(adam->m_b1, (size_t)model->h_dim) &&
           all_finite_f32(adam->v_b1, (size_t)model->h_dim) &&
           all_finite_f32(adam->m_w2.data,
                          (size_t)model->w2.rows * (size_t)model->w2.cols) &&
           all_finite_f32(adam->v_w2.data,
                          (size_t)model->w2.rows * (size_t)model->w2.cols) &&
           all_finite_f32(adam->m_b2, (size_t)ML_MODEL_VOCAB_SIZE) &&
           all_finite_f32(adam->v_b2, (size_t)ML_MODEL_VOCAB_SIZE);
}

static int adam_calculate_update(f32 param,
                                 f32 grad,
                                 f32 m,
                                 f32 v,
                                 f32 lr,
                                 f32 beta1,
                                 f32 beta2,
                                 f32 eps,
                                 f32 bias_correction1,
                                 f32 bias_correction2,
                                 f32* out_param,
                                 f32* out_m,
                                 f32* out_v) {
    const double next_m_double = (double)beta1 * (double)m +
                                 (1.0 - (double)beta1) * (double)grad;
    const double next_v_double = (double)beta2 * (double)v +
                                 (1.0 - (double)beta2) * (double)grad * (double)grad;
    f32 next_m;
    f32 next_v;
    double m_hat;
    double v_hat;
    double next_param;

    if (!isfinite(next_m_double) || !isfinite(next_v_double) ||
        next_m_double > (double)FLT_MAX || next_m_double < -(double)FLT_MAX ||
        next_v_double < 0.0 || next_v_double > (double)FLT_MAX) {
        return 0;
    }

    next_m = (f32)next_m_double;
    next_v = (f32)next_v_double;
    m_hat = (double)next_m / (double)bias_correction1;
    v_hat = (double)next_v / (double)bias_correction2;
    if (!isfinite(m_hat) || !isfinite(v_hat) || v_hat < 0.0) {
        return 0;
    }

    next_param = (double)param -
                 (double)lr * m_hat / (sqrt(v_hat) + (double)eps);
    if (!isfinite(next_param) ||
        next_param > (double)FLT_MAX || next_param < -(double)FLT_MAX) {
        return 0;
    }

    if (out_param != NULL) {
        *out_param = (f32)next_param;
    }
    if (out_m != NULL) {
        *out_m = next_m;
    }
    if (out_v != NULL) {
        *out_v = next_v;
    }

    return 1;
}

static int adam_update_array_is_finite(const f32* param,
                                       const f32* grad,
                                       const f32* m,
                                       const f32* v,
                                       size_t n,
                                       f32 lr,
                                       f32 beta1,
                                       f32 beta2,
                                       f32 eps,
                                       f32 bias_correction1,
                                       f32 bias_correction2) {
    size_t i;

    for (i = 0; i < n; ++i) {
        if (!adam_calculate_update(param[i], grad[i], m[i], v[i],
                                   lr, beta1, beta2, eps,
                                   bias_correction1, bias_correction2,
                                   NULL, NULL, NULL)) {
            return 0;
        }
    }

    return 1;
}

static void adam_update_array(f32* param,
                              const f32* grad,
                              f32* m,
                              f32* v,
                              size_t n,
                              f32 lr,
                              f32 beta1,
                              f32 beta2,
                              f32 eps,
                              f32 bias_correction1,
                              f32 bias_correction2) {
    size_t i;

    for (i = 0; i < n; ++i) {
        f32 next_param = param[i];
        f32 next_m = m[i];
        f32 next_v = v[i];

        (void)adam_calculate_update(param[i], grad[i], m[i], v[i],
                                    lr, beta1, beta2, eps,
                                    bias_correction1, bias_correction2,
                                    &next_param, &next_m, &next_v);
        param[i] = next_param;
        m[i] = next_m;
        v[i] = next_v;
    }
}

ml_status ml_model_apply_gradients_adam(ml_model* model,
                                        const ml_model_gradients* grad,
                                        ml_adam_state* adam,
                                        f32 lr,
                                        f32 beta1,
                                        f32 beta2,
                                        f32 eps) {
    f32 bias_correction1;
    f32 bias_correction2;
    size_t embedding_count;
    size_t w1_count;
    size_t w2_count;

    if (!ml_model_is_valid(model) || !ml_model_gradients_is_valid(grad, model) ||
        !ml_adam_state_is_valid(adam, model)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!isfinite((double)lr) || !isfinite((double)beta1) || !isfinite((double)beta2) ||
        !isfinite((double)eps) || !(lr > 0.0f) || !(beta1 > 0.0f && beta1 < 1.0f) ||
        !(beta2 > 0.0f && beta2 < 1.0f) || !(eps > 0.0f) ||
        adam->step < 0 || adam->step == LONG_MAX) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_optimizer_storage_is_disjoint(model, grad, adam)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }

    if (!ml_model_parameters_are_finite(model) ||
        !ml_model_gradients_are_finite(grad, model) ||
        !ml_adam_state_is_finite(adam, model)) {
        return ML_STATUS_INVALID_STATE;
    }

    bias_correction1 = 1.0f - powf(beta1, (f32)(adam->step + 1));
    bias_correction2 = 1.0f - powf(beta2, (f32)(adam->step + 1));

    if (!isfinite((double)bias_correction1) || !isfinite((double)bias_correction2) ||
        !(bias_correction1 > 0.0f) || !(bias_correction2 > 0.0f)) {
        return ML_STATUS_INVALID_STATE;
    }

    embedding_count = (size_t)model->embedding.rows * (size_t)model->embedding.cols;
    w1_count = (size_t)model->w1.rows * (size_t)model->w1.cols;
    w2_count = (size_t)model->w2.rows * (size_t)model->w2.cols;

    if (!adam_update_array_is_finite(model->embedding.data, grad->d_embedding.data,
                                     adam->m_embedding.data, adam->v_embedding.data,
                                     embedding_count, lr, beta1, beta2, eps,
                                     bias_correction1, bias_correction2) ||
        !adam_update_array_is_finite(model->w1.data, grad->d_w1.data,
                                     adam->m_w1.data, adam->v_w1.data,
                                     w1_count, lr, beta1, beta2, eps,
                                     bias_correction1, bias_correction2) ||
        !adam_update_array_is_finite(model->b1, grad->d_b1,
                                     adam->m_b1, adam->v_b1, (size_t)model->h_dim,
                                     lr, beta1, beta2, eps,
                                     bias_correction1, bias_correction2) ||
        !adam_update_array_is_finite(model->w2.data, grad->d_w2.data,
                                     adam->m_w2.data, adam->v_w2.data,
                                     w2_count, lr, beta1, beta2, eps,
                                     bias_correction1, bias_correction2) ||
        !adam_update_array_is_finite(model->b2, grad->d_b2,
                                     adam->m_b2, adam->v_b2,
                                     (size_t)ML_MODEL_VOCAB_SIZE,
                                     lr, beta1, beta2, eps,
                                     bias_correction1, bias_correction2)) {
        return ML_STATUS_INVALID_STATE;
    }

    adam->step += 1;

    adam_update_array(model->embedding.data, grad->d_embedding.data,
                      adam->m_embedding.data, adam->v_embedding.data, embedding_count,
                      lr, beta1, beta2, eps, bias_correction1, bias_correction2);

    adam_update_array(model->w1.data, grad->d_w1.data,
                      adam->m_w1.data, adam->v_w1.data, w1_count,
                      lr, beta1, beta2, eps, bias_correction1, bias_correction2);

    adam_update_array(model->b1, grad->d_b1, adam->m_b1, adam->v_b1, model->h_dim,
                      lr, beta1, beta2, eps, bias_correction1, bias_correction2);

    adam_update_array(model->w2.data, grad->d_w2.data,
                      adam->m_w2.data, adam->v_w2.data, w2_count,
                      lr, beta1, beta2, eps, bias_correction1, bias_correction2);

    adam_update_array(model->b2, grad->d_b2, adam->m_b2, adam->v_b2, ML_MODEL_VOCAB_SIZE,
                      lr, beta1, beta2, eps, bias_correction1, bias_correction2);

    return ML_STATUS_OK;
}

/* CRC-32 detects accidental corruption; it is not authentication. */
uint32_t ml_checkpoint_crc32(uint32_t crc, const void* data, size_t bytes) {
    const unsigned char* p = (const unsigned char*)data;
    size_t i;
    for (i = 0; i < bytes; ++i) {
        unsigned bit;
        crc ^= p[i];
        for (bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return crc;
}

static int checkpoint_transfer(FILE* file, void* data, size_t bytes, int writing, uint32_t* crc) {
    if (bytes == 0) return 1;
    if ((writing ? fwrite(data, 1, bytes, file) : fread(data, 1, bytes, file)) != bytes) return 0;
    *crc = ml_checkpoint_crc32(*crc, data, bytes);
    return 1;
}

static uint64_t checkpoint_parameter_bytes(int ctx, int dim, int hidden) {
    uint64_t count;
    if (ctx <= 0 || dim <= 0 || hidden <= 0 || ctx > INT_MAX / dim) return 0;
    count = 256ULL * (unsigned)dim + (uint64_t)(ctx * dim) * (unsigned)hidden +
            (unsigned)hidden + 256ULL * (unsigned)hidden + 256ULL;
    if (count > ML_CKPT_MAX_BYTES / sizeof(f32)) return ML_CKPT_MAX_BYTES + 1;
    return count * sizeof(f32);
}

static int checkpoint_parameters(FILE* file, ml_model* model, int writing, uint32_t* crc) {
    return checkpoint_transfer(file, model->embedding.data, (size_t)256 * model->d_embed * sizeof(f32), writing, crc) &&
           checkpoint_transfer(file, model->w1.data, (size_t)model->ctx * model->d_embed * model->h_dim * sizeof(f32), writing, crc) &&
           checkpoint_transfer(file, model->b1, (size_t)model->h_dim * sizeof(f32), writing, crc) &&
           checkpoint_transfer(file, model->w2.data, (size_t)model->h_dim * 256 * sizeof(f32), writing, crc) &&
           checkpoint_transfer(file, model->b2, 256 * sizeof(f32), writing, crc);
}

ml_status ml_model_save_checkpoint(const ml_model* model, const char* path) {
    return ml_model_save_checkpoint_extended(model, path, NULL, 0);
}

ml_status ml_model_save_checkpoint_extended(const ml_model* model, const char* path,
                                            const void* extension, size_t extension_bytes) {
    FILE* file;
    char* temp_path;
    ml_ckpt_header header;
    uint64_t length = extension_bytes;
    uint32_t crc = UINT32_MAX;
    uint32_t checksum;
    ml_status status = ML_STATUS_OK;
    if (!ml_model_is_valid(model) || path == NULL || (extension == NULL && extension_bytes != 0))
        return ML_STATUS_INVALID_ARGUMENT;
    if (!ml_model_parameters_are_finite(model)) return ML_STATUS_INVALID_STATE;
    if (length > ML_CKPT_MAX_BYTES - sizeof(header) - sizeof(length) - sizeof(crc) ||
        checkpoint_parameter_bytes(model->ctx, model->d_embed, model->h_dim) >
        ML_CKPT_MAX_BYTES - length - sizeof(header) - sizeof(length) - sizeof(crc))
        return ML_STATUS_INVALID_ARGUMENT;
    file = ml_checkpoint_open_temp(path, &temp_path);
    if (file == NULL) return ML_STATUS_IO_ERROR;
    header.magic = ML_CKPT_MAGIC;
    header.version = ML_CKPT_VERSION;
    header.ctx = model->ctx;
    header.d_embed = model->d_embed;
    header.h_dim = model->h_dim;
    if (!checkpoint_transfer(file, &header, sizeof(header), 1, &crc) ||
        !checkpoint_parameters(file, (ml_model*)model, 1, &crc) ||
        !checkpoint_transfer(file, &length, sizeof(length), 1, &crc) ||
        !checkpoint_transfer(file, (void*)extension, extension_bytes, 1, &crc)) status = ML_STATUS_IO_ERROR;
    checksum = crc ^ UINT32_MAX;
    if (status == ML_STATUS_OK && fwrite(&checksum, sizeof(checksum), 1, file) != 1) status = ML_STATUS_IO_ERROR;
    if (status == ML_STATUS_OK && fflush(file) != 0) status = ML_STATUS_IO_ERROR;
    if (status == ML_STATUS_OK) {
#ifdef _WIN32
        if (!FlushFileBuffers((HANDLE)_get_osfhandle(_fileno(file)))) status = ML_STATUS_IO_ERROR;
#else
        if (fsync(fileno(file)) != 0) status = ML_STATUS_IO_ERROR;
#endif
    }
    if (fclose(file) != 0) status = ML_STATUS_IO_ERROR;
    if (status == ML_STATUS_OK && !ml_checkpoint_replace_file(temp_path, path)) status = ML_STATUS_IO_ERROR;
    if (status != ML_STATUS_OK) remove(temp_path);
    free(temp_path);
    return status;
}

ml_status ml_model_load_checkpoint(ml_model* model, const char* path) {
    void* extension = NULL;
    size_t bytes = 0;
    ml_status status = ml_model_load_checkpoint_extended(model, path, &extension, &bytes);
    free(extension);
    return status;
}

ml_status ml_model_load_checkpoint_extended(ml_model* model, const char* path,
                                            void** extension, size_t* extension_bytes) {
    FILE* file;
    ml_ckpt_header header;
    ml_model loaded;
    void* extra = NULL;
    uint64_t parameters;
    uint64_t length = 0;
    uint32_t crc = UINT32_MAX;
    uint32_t checksum;
    long file_size;
    ml_status status = ML_STATUS_ERROR;
    if (model == NULL || path == NULL || extension == NULL || extension_bytes == NULL) return ML_STATUS_INVALID_ARGUMENT;
    if (!ml_model_is_valid(model) && !ml_model_is_empty_state(model)) return ML_STATUS_INVALID_STATE;
    ml_model_set_empty(&loaded);
    file = fopen(path, "rb");
    if (file == NULL) return ML_STATUS_IO_ERROR;
    if (fseek(file, 0, SEEK_END) != 0 || (file_size = ftell(file)) < 0 ||
        (uint64_t)file_size > ML_CKPT_MAX_BYTES || fseek(file, 0, SEEK_SET) != 0) goto cleanup;
    if (!checkpoint_transfer(file, &header, sizeof(header), 0, &crc)) goto cleanup;
    if (header.magic != ML_CKPT_MAGIC || (header.version != 1u && header.version != ML_CKPT_VERSION)) goto cleanup;
    parameters = checkpoint_parameter_bytes(header.ctx, header.d_embed, header.h_dim);
    if (parameters == 0 || parameters > ML_CKPT_MAX_BYTES - sizeof(header)) goto cleanup;
    if (header.version == 1u) {
        if ((uint64_t)file_size != sizeof(header) + parameters) goto cleanup;
    } else {
        if (fseek(file, (long)(sizeof(header) + parameters), SEEK_SET) != 0 ||
            fread(&length, sizeof(length), 1, file) != 1 || length > ML_CKPT_MAX_BYTES ||
            (uint64_t)file_size != sizeof(header) + parameters + sizeof(length) + length + sizeof(checksum)) goto cleanup;
    }
    /* Validate exact size and a fixed memory budget before any model allocation. */
    if (fseek(file, (long)sizeof(header), SEEK_SET) != 0) goto cleanup;
    loaded.ctx = header.ctx;
    loaded.d_embed = header.d_embed;
    loaded.h_dim = header.h_dim;
    loaded.embedding = mat_alloc(256, loaded.d_embed);
    loaded.w1 = mat_alloc(loaded.ctx * loaded.d_embed, loaded.h_dim);
    loaded.b1 = (f32*)calloc((size_t)loaded.h_dim, sizeof(f32));
    loaded.w2 = mat_alloc(loaded.h_dim, 256);
    loaded.b2 = (f32*)calloc(256, sizeof(f32));
    if (!ml_model_is_valid(&loaded) || !checkpoint_parameters(file, &loaded, 0, &crc)) goto cleanup;
    if (header.version != 1u) {
        uint64_t read_length;
        if (!checkpoint_transfer(file, &read_length, sizeof(read_length), 0, &crc) || read_length != length) goto cleanup;
        if (length != 0) {
            extra = malloc((size_t)length);
            if (extra == NULL || !checkpoint_transfer(file, extra, (size_t)length, 0, &crc)) goto cleanup;
        }
        if (fread(&checksum, sizeof(checksum), 1, file) != 1 || checksum != (crc ^ UINT32_MAX)) goto cleanup;
    }
    if (fgetc(file) != EOF || ferror(file) || !ml_model_parameters_are_finite(&loaded)) goto cleanup;
    status = ML_STATUS_OK;
cleanup:
    if (fclose(file) != 0) status = ML_STATUS_IO_ERROR;
    if (status == ML_STATUS_OK) {
        ml_model_free(model);
        *model = loaded;
        *extension = extra;
        *extension_bytes = (size_t)length;
    } else {
        ml_model_free(&loaded);
        free(extra);
    }
    return status;
}

int ml_model_is_valid(const ml_model* model) {
    if (model == NULL) {
        return 0;
    }

    if (model->ctx <= 0 || model->d_embed <= 0 || model->h_dim <= 0) {
        return 0;
    }

    if (model->ctx > INT_MAX / model->d_embed) {
        return 0;
    }

    if (model->embedding.data == NULL ||
        model->embedding.rows != ML_MODEL_VOCAB_SIZE ||
        model->embedding.cols != model->d_embed) {
        return 0;
    }

    if (model->w1.data == NULL ||
        model->w1.rows != model->ctx * model->d_embed ||
        model->w1.cols != model->h_dim) {
        return 0;
    }

    if (model->b1 == NULL) {
        return 0;
    }

    if (model->w2.data == NULL ||
        model->w2.rows != model->h_dim ||
        model->w2.cols != ML_MODEL_VOCAB_SIZE) {
        return 0;
    }

    if (model->b2 == NULL) {
        return 0;
    }

    return ml_optimizer_storage_is_disjoint(model, NULL, NULL);
}
