#include "ml_transformer_test.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "ml_console.h"
#include "ml_transformer.h"

static int mat_is_empty_for_test(const mat_t* m) {
    return m->data == NULL && m->rows == 0 && m->cols == 0;
}

static int transformer_is_empty_for_test(const ml_transformer* t) {
    return t != NULL &&
           t->config.d_model == 0 && t->config.d_ff == 0 &&
           t->config.n_layers == 0 && t->config.max_seq_len == 0 &&
           t->config.n_heads == 0 &&
           t->param_count == 0u &&
           t->allocator.calloc_fn == NULL && t->allocator.free_fn == NULL &&
           t->allocator.ctx == NULL &&
           mat_is_empty_for_test(&t->token_embedding) &&
           mat_is_empty_for_test(&t->pos_embedding) &&
           t->blocks == NULL &&
           t->ln_f_gamma == NULL && t->ln_f_beta == NULL &&
           mat_is_empty_for_test(&t->w_out) &&
           t->b_out == NULL;
}

/* ---- Function 1: ml_transformer_set_empty ---- */

static ml_status transformer_test_set_empty_resets_every_field(void) {
    ml_transformer t;
    ml_transformer zero;

    /* Garbage first: set_empty must overwrite every field, not rely on zeroed input. */
    memset(&t, 0xAB, sizeof(t));
    memset(&zero, 0, sizeof(zero));
    ml_transformer_set_empty(&t);
    if (!transformer_is_empty_for_test(&t) || memcmp(&t, &zero, sizeof(t)) != 0) {
        return ML_STATUS_ERROR;
    }

    /* Idempotent: a second call leaves the same empty state. */
    ml_transformer_set_empty(&t);
    return transformer_is_empty_for_test(&t) && memcmp(&t, &zero, sizeof(t)) == 0
               ? ML_STATUS_OK
               : ML_STATUS_ERROR;
}

static ml_status transformer_test_set_empty_null_is_noop(void) {
    ml_transformer_set_empty(NULL);
    return ML_STATUS_OK;
}

/* ---- Function 2: parameter count and byte size ---- */

#define TR3_SIZE_SENTINEL ((size_t)0x5A5A5A5Au)

/*
 * A d_model that fits int on every target but is large enough that, with a
 * 64-bit size_t, d*d*4 is about 9e18: it fits size_t, four times it does not,
 * and three blocks of it do not.
 */
#define TR3_LARGE_DIM 1500000000

typedef struct {
    ml_transformer_config config;
    size_t count;
    size_t bytes;
} transformer_count_case;

/*
 * The six count-check configurations. count/bytes were computed by hand from
 * P = (514+S)d + 256 + N(4d^2 + 5d + F(2d+1)) before any code existed
 * (docs/TR3_EXECUTION_PLAN.md); bytes = 4 * count.
 * Field order: d_model, d_ff, n_layers, max_seq_len, n_heads.
 */
static const transformer_count_case k_count_cases[] = {
    { { 1, 4, 1, 1, 1 }, 792u, 3168u },
    { { 2, 8, 1, 4, 1 }, 1358u, 5432u },
    { { 4, 16, 2, 8, 1 }, 2800u, 11200u },
    { { 8, 32, 3, 16, 1 }, 7016u, 28064u },
    { { 16, 64, 2, 32, 1 }, 15424u, 61696u },
    { { 32, 128, 4, 64, 1 }, 69056u, 276224u },
};
#define TR3_COUNT_CASES (sizeof(k_count_cases) / sizeof(k_count_cases[0]))

/* Independent oracle: the closed formula from the brief, in 64-bit math. */
static unsigned long long formula_count_for_test(const ml_transformer_config* c) {
    const unsigned long long d = (unsigned long long)c->d_model;
    const unsigned long long f = (unsigned long long)c->d_ff;
    const unsigned long long n = (unsigned long long)c->n_layers;
    const unsigned long long s = (unsigned long long)c->max_seq_len;

    return (514ULL + s) * d + 256ULL + n * (4ULL * d * d + 5ULL * d + f * (2ULL * d + 1ULL));
}

static ml_status transformer_test_count_known_values_and_formula(void) {
    size_t i;

    for (i = 0; i < TR3_COUNT_CASES; ++i) {
        const transformer_count_case* c = &k_count_cases[i];
        size_t count = TR3_SIZE_SENTINEL;
        size_t bytes = TR3_SIZE_SENTINEL;

        if (ml_transformer_config_param_count(&c->config, &count) != ML_STATUS_OK ||
            ml_transformer_config_param_bytes(&c->config, &bytes) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        if (count != c->count || bytes != c->bytes ||
            (unsigned long long)count != formula_count_for_test(&c->config) ||
            bytes != count * sizeof(f32)) {
            return ML_STATUS_ERROR;
        }
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_count_formula_sweep(void) {
    static const int dims[] = { 1, 2, 3, 6 };
    static const int ffs[] = { 1, 3, 7 };
    static const int layers[] = { 1, 2, 5 };
    static const int seqs[] = { 1, 2, 9 };
    size_t a, b, c, e;

    for (a = 0; a < sizeof(dims) / sizeof(dims[0]); ++a) {
        for (b = 0; b < sizeof(ffs) / sizeof(ffs[0]); ++b) {
            for (c = 0; c < sizeof(layers) / sizeof(layers[0]); ++c) {
                for (e = 0; e < sizeof(seqs) / sizeof(seqs[0]); ++e) {
                    ml_transformer_config cfg;
                    size_t count = 0u;

                    cfg.d_model = dims[a];
                    cfg.d_ff = ffs[b];
                    cfg.n_layers = layers[c];
                    cfg.max_seq_len = seqs[e];
                    cfg.n_heads = 1;
                    if (ml_transformer_config_param_count(&cfg, &count) != ML_STATUS_OK ||
                        (unsigned long long)count != formula_count_for_test(&cfg)) {
                        return ML_STATUS_ERROR;
                    }
                }
            }
        }
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_config_head_dim(void) {
    ml_transformer_config config = { 12, 16, 2, 8, 3 };
    int head_dim = -17;

    if (ml_transformer_config_head_dim(&config, &head_dim) != ML_STATUS_OK ||
        head_dim != 4 ||
        ml_transformer_config_head_dim(NULL, &head_dim) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_config_head_dim(&config, NULL) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }

    config.n_heads = 0;
    if (ml_transformer_config_head_dim(&config, &head_dim) != ML_STATUS_INVALID_ARGUMENT ||
        head_dim != 4) {
        return ML_STATUS_ERROR;
    }
    config.n_heads = -1;
    if (ml_transformer_config_head_dim(&config, &head_dim) != ML_STATUS_INVALID_ARGUMENT ||
        head_dim != 4) {
        return ML_STATUS_ERROR;
    }
    config.n_heads = 5;
    if (ml_transformer_config_head_dim(&config, &head_dim) != ML_STATUS_INVALID_ARGUMENT ||
        head_dim != 4) {
        return ML_STATUS_ERROR;
    }
    config.n_heads = 24;
    return ml_transformer_config_head_dim(&config, &head_dim) == ML_STATUS_INVALID_ARGUMENT &&
                   head_dim == 4
               ? ML_STATUS_OK
               : ML_STATUS_ERROR;
}

static ml_status transformer_test_split_merge_heads_known_answer(void) {
    static const f32 expected_split[16] = {
        0.0f, 1.0f, 4.0f, 5.0f,
        2.0f, 3.0f, 6.0f, 7.0f,
        8.0f, 9.0f, 12.0f, 13.0f,
        10.0f, 11.0f, 14.0f, 15.0f
    };
    mat_t packed = mat_alloc(4, 4);
    mat_t head_major = mat_alloc(8, 2);
    mat_t merged = mat_alloc(4, 4);
    ml_status result = ML_STATUS_ERROR;
    size_t i;

    if (packed.data == NULL || head_major.data == NULL || merged.data == NULL) goto done;
    for (i = 0u; i < 16u; ++i) packed.data[i] = (f32)i;
    if (ml_transformer_split_heads(head_major, packed, 2, 2, 2) != ML_STATUS_OK ||
        memcmp(head_major.data, expected_split, sizeof(expected_split)) != 0 ||
        ml_transformer_merge_heads(merged, head_major, 2, 2, 2) != ML_STATUS_OK ||
        memcmp(merged.data, packed.data, 16u * sizeof(f32)) != 0) {
        goto done;
    }
    result = ML_STATUS_OK;
done:
    mat_free(&packed);
    mat_free(&head_major);
    mat_free(&merged);
    return result;
}

static int transformer_all_equal(const f32* values, size_t count, f32 expected) {
    size_t i;
    for (i = 0u; i < count; ++i) {
        if (values[i] != expected) return 0;
    }
    return 1;
}

static ml_status transformer_test_split_merge_heads_reject_invalid(void) {
    f32 packed_values[8] = { 0.0f, 1.0f, 2.0f, 3.0f,
                             4.0f, 5.0f, 6.0f, 7.0f };
    f32 output_values[8];
    mat_t packed = { packed_values, 2, 4 };
    mat_t head_major = { output_values, 4, 2 };
    mat_t wrong_shape = { output_values, 2, 4 };
    mat_t overlapping = { packed_values, 4, 2 };
    mat_t overflow_packed = { packed_values, 1, 4 };
    mat_t overflow_heads = { output_values, 1, 4 };

    mat_fill(head_major, 19.0f);
    if (ml_transformer_split_heads(head_major, packed, 1, 2, 0) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_split_heads(head_major, packed, 1, 2, 3) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_split_heads(wrong_shape, packed, 1, 2, 2) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_split_heads(overlapping, packed, 1, 2, 2) !=
            ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_split_heads(overflow_heads, overflow_packed,
                                   INT_MAX, 2, 1) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_merge_heads(packed, wrong_shape, 1, 2, 2) !=
            ML_STATUS_INVALID_ARGUMENT ||
        !transformer_all_equal(output_values, 8u, 19.0f)) {
        return ML_STATUS_ERROR;
    }
    return ML_STATUS_OK;
}

static ml_status transformer_test_count_rejects_invalid_arguments(void) {
    const ml_transformer_config good = { 4, 16, 2, 8, 1 };
    ml_transformer_config bad;
    size_t count = TR3_SIZE_SENTINEL;
    size_t bytes = TR3_SIZE_SENTINEL;
    int field;
    int value;
    static const int bad_values[] = { 0, -1 };

    if (ml_transformer_config_param_count(NULL, &count) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_config_param_count(&good, NULL) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_config_param_bytes(NULL, &bytes) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_config_param_bytes(&good, NULL) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }

    /* Each of the five dimensions, set to zero and to a negative value. */
    for (field = 0; field < 5; ++field) {
        for (value = 0; value < 2; ++value) {
            bad = good;
            switch (field) {
            case 0: bad.d_model = bad_values[value]; break;
            case 1: bad.d_ff = bad_values[value]; break;
            case 2: bad.n_layers = bad_values[value]; break;
            case 3: bad.max_seq_len = bad_values[value]; break;
            default: bad.n_heads = bad_values[value]; break;
            }

            if (ml_transformer_config_param_count(&bad, &count) != ML_STATUS_INVALID_ARGUMENT ||
                ml_transformer_config_param_bytes(&bad, &bytes) != ML_STATUS_INVALID_ARGUMENT) {
                return ML_STATUS_ERROR;
            }
        }
    }

    /* Failure never touches the output. */
    return (count == TR3_SIZE_SENTINEL && bytes == TR3_SIZE_SENTINEL) ? ML_STATUS_OK
                                                                      : ML_STATUS_ERROR;
}

static ml_status transformer_test_count_overflow_is_rejected(void) {
    ml_transformer_config cfg;
    size_t count = TR3_SIZE_SENTINEL;
    size_t bytes = TR3_SIZE_SENTINEL;

    /* Overflows size_t on both 32- and 64-bit targets. */
    cfg.d_model = INT_MAX;
    cfg.d_ff = INT_MAX;
    cfg.n_layers = INT_MAX;
    cfg.max_seq_len = INT_MAX;
    cfg.n_heads = 1;
    if (ml_transformer_config_param_count(&cfg, &count) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_config_param_bytes(&cfg, &bytes) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }

#if SIZE_MAX > 0xFFFFFFFFu
    /* 64-bit: d*d alone fits, but three blocks of 4*d*d do not. */
    cfg.d_model = TR3_LARGE_DIM;
    cfg.d_ff = 1;
    cfg.n_layers = 3;
    cfg.max_seq_len = 1;
    cfg.n_heads = 1;
    if (ml_transformer_config_param_count(&cfg, &count) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }
#endif

    return (count == TR3_SIZE_SENTINEL && bytes == TR3_SIZE_SENTINEL) ? ML_STATUS_OK
                                                                      : ML_STATUS_ERROR;
}

static ml_status transformer_test_bytes_overflow_when_count_fits(void) {
#if SIZE_MAX > 0xFFFFFFFFu
    /* P is about 9.0e18: below SIZE_MAX (1.8e19) but 4*P is above it. */
    ml_transformer_config cfg;
    size_t count = 0u;
    size_t bytes = TR3_SIZE_SENTINEL;

    cfg.d_model = TR3_LARGE_DIM;
    cfg.d_ff = 1;
    cfg.n_layers = 1;
    cfg.max_seq_len = 1;
    cfg.n_heads = 1;

    if (ml_transformer_config_param_count(&cfg, &count) != ML_STATUS_OK ||
        count <= SIZE_MAX / sizeof(f32) ||
        (unsigned long long)count != formula_count_for_test(&cfg)) {
        return ML_STATUS_ERROR;
    }

    if (ml_transformer_config_param_bytes(&cfg, &bytes) != ML_STATUS_INVALID_ARGUMENT ||
        bytes != TR3_SIZE_SENTINEL) {
        return ML_STATUS_ERROR;
    }
#endif
    /* 32-bit size_t: the previous overflow test already covers the byte check. */
    return ML_STATUS_OK;
}

#if SIZE_MAX == 0xFFFFFFFFFFFFFFFFu
/*
 * Configurations that land exactly on the overflow-helper boundaries, found by
 * solving the count formula (a scratch search outside the repository). Both are
 * pure arithmetic through the public API, so they need no allocation.
 * Field order: d_model, d_ff, n_layers, max_seq_len, n_heads.
 *
 * k_count_equals_size_max: count == SIZE_MAX exactly, so the final
 *   checked_add(total, 256) must accept a sum equal to SIZE_MAX.
 * k_bytes_window: count lies in (SIZE_MAX/5, SIZE_MAX/4], so
 *   checked_mul(count, 4) is called with 4 == SIZE_MAX / count and must accept
 *   a product that still fits.
 */
static const ml_transformer_config k_count_equals_size_max = {
    2147450880, 65279, 1, 131069, 1
};
static const ml_transformer_config k_bytes_window = { 1000000000, 1, 1, 1, 1 };
#define TR3_WINDOW_COUNT 4000000522000000257ULL
#define TR3_WINDOW_BYTES 16000002088000001028ULL
#endif

static ml_status transformer_test_count_and_bytes_at_exact_size_boundaries(void) {
#if SIZE_MAX == 0xFFFFFFFFFFFFFFFFu
    size_t count = 0u;
    size_t bytes = TR3_SIZE_SENTINEL;

    /* A count of exactly SIZE_MAX is representable and must be reported; its
     * byte size is not, and must be rejected without touching the output. */
    if (ml_transformer_config_param_count(&k_count_equals_size_max, &count) != ML_STATUS_OK ||
        count != SIZE_MAX ||
        (unsigned long long)count != formula_count_for_test(&k_count_equals_size_max)) {
        return ML_STATUS_ERROR;
    }

    if (ml_transformer_config_param_bytes(&k_count_equals_size_max, &bytes) !=
            ML_STATUS_INVALID_ARGUMENT ||
        bytes != TR3_SIZE_SENTINEL) {
        return ML_STATUS_ERROR;
    }

    /* A count whose byte size still fits, where SIZE_MAX / count == 4 exactly. */
    count = 0u;
    if (ml_transformer_config_param_count(&k_bytes_window, &count) != ML_STATUS_OK ||
        (unsigned long long)count != TR3_WINDOW_COUNT ||
        (unsigned long long)count != formula_count_for_test(&k_bytes_window) ||
        count <= SIZE_MAX / 5u || count > SIZE_MAX / sizeof(f32)) {
        return ML_STATUS_ERROR;
    }

    bytes = 0u;
    if (ml_transformer_config_param_bytes(&k_bytes_window, &bytes) != ML_STATUS_OK ||
        (unsigned long long)bytes != TR3_WINDOW_BYTES ||
        bytes != count * sizeof(f32)) {
        return ML_STATUS_ERROR;
    }
#endif
    /* Other widths of size_t: these exact values are specific to 64 bits. */
    return ML_STATUS_OK;
}

static ml_status transformer_test_model_queries_follow_config(void) {
    ml_transformer t;
    size_t count = TR3_SIZE_SENTINEL;
    size_t bytes = TR3_SIZE_SENTINEL;

    ml_transformer_set_empty(&t);

    /* An empty model has no valid configuration. */
    if (ml_transformer_param_count(&t, &count) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_param_bytes(&t, &bytes) != ML_STATUS_INVALID_ARGUMENT ||
        count != TR3_SIZE_SENTINEL || bytes != TR3_SIZE_SENTINEL) {
        return ML_STATUS_ERROR;
    }

    if (ml_transformer_param_count(NULL, &count) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_param_bytes(NULL, &bytes) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_param_count(&t, NULL) != ML_STATUS_INVALID_ARGUMENT ||
        ml_transformer_param_bytes(&t, NULL) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }

    /* The queries read only the config, so no buffers are needed for this check. */
    t.config = k_count_cases[3].config;
    if (ml_transformer_param_count(&t, &count) != ML_STATUS_OK ||
        ml_transformer_param_bytes(&t, &bytes) != ML_STATUS_OK ||
        count != k_count_cases[3].count || bytes != k_count_cases[3].bytes) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

/* ---- Function 3: ml_transformer_init ---- */

/* Absolute tolerance for values that must equal a known constant (1, 0). */
#define TR3_FLOAT_TOLERANCE 1e-6

/* Embedding init half-width fixed by the TR3 brief/ARCHITECTURE: U[-0.02, 0.02). */
#define TR3_EMBEDDING_BOUND 0.02f

/* A random matrix's sample std must reach this fraction of its theoretical std. */
#define TR3_MIN_STD_FRACTION 0.5

/* Expected LayerNorm epsilon and the tolerance for comparing the macro to it. */
#define TR3_EXPECTED_EPSILON 1e-5
#define TR3_EPSILON_TOLERANCE 1e-9

/*
 * Tracking allocator: counts calls, can fail the call with a given 0-based index,
 * and records live pointers so leaks and invalid/double frees are detectable.
 */
#define TR3_TRACKER_CAPACITY 256u
#define TR3_NEVER ((size_t)-1)

typedef struct {
    void* live[TR3_TRACKER_CAPACITY];
    size_t live_count;
    size_t calls;
    size_t fail_at;
    size_t bad_frees;
    size_t overflowed;
} tr3_tracker;

static void tracker_reset(tr3_tracker* t, size_t fail_at) {
    memset(t, 0, sizeof(*t));
    t->fail_at = fail_at;
}

static void* tracker_calloc(void* ctx, size_t count, size_t size) {
    tr3_tracker* t = (tr3_tracker*)ctx;
    void* p;
    const size_t index = t->calls++;

    if (index == t->fail_at) {
        return NULL;
    }
    if (t->live_count >= TR3_TRACKER_CAPACITY) {
        t->overflowed++;
        return NULL;
    }

    p = calloc(count, size);
    if (p != NULL) {
        t->live[t->live_count++] = p;
    }
    return p;
}

static void tracker_free(void* ctx, void* ptr) {
    tr3_tracker* t = (tr3_tracker*)ctx;
    size_t i;

    for (i = 0; i < t->live_count; ++i) {
        if (t->live[i] == ptr) {
            t->live[i] = t->live[--t->live_count];
            free(ptr);
            return;
        }
    }

    /* Unknown or already-freed pointer: record it and do NOT pass it to free. */
    t->bad_frees++;
}

static ml_transformer_allocator tracker_allocator(tr3_tracker* t) {
    ml_transformer_allocator a;

    a.calloc_fn = tracker_calloc;
    a.free_fn = tracker_free;
    a.ctx = t;
    return a;
}

/* Number of separate allocations init must make: blocks array + 2 + 12N + 4. */
static size_t expected_allocations_for_test(const ml_transformer_config* c) {
    return 7u + 12u * (size_t)c->n_layers;
}

/* One parameter group, described independently of the mat_t metadata. */
typedef enum { TR3_RANDOM, TR3_ONE, TR3_ZERO } tr3_kind;

typedef struct {
    const f32* data;
    int rows;
    int cols;
    tr3_kind kind;
    f32 bound; /* half-width of the uniform draw (TR3_RANDOM only) */
} tr3_group;

#define TR3_MAX_GROUPS 128u

static f32 xavier_bound_for_test(int fan_in, int fan_out) {
    return (f32)sqrt(6.0 / ((double)fan_in + (double)fan_out));
}

static size_t group_add(tr3_group* g, size_t n, const f32* data, int rows, int cols,
                        tr3_kind kind, f32 bound) {
    if (n < TR3_MAX_GROUPS) {
        g[n].data = data;
        g[n].rows = rows;
        g[n].cols = cols;
        g[n].kind = kind;
        g[n].bound = bound;
    }
    return n + 1u;
}

/* Lists every parameter group with its EXPECTED shape and init class. */
static size_t collect_groups(const ml_transformer* t, tr3_group* g) {
    const int d = t->config.d_model;
    const int f = t->config.d_ff;
    const f32 emb = TR3_EMBEDDING_BOUND;
    size_t n = 0u;
    int i;

    n = group_add(g, n, t->token_embedding.data, ML_TRANSFORMER_VOCAB_SIZE, d, TR3_RANDOM, emb);
    n = group_add(g, n, t->pos_embedding.data, t->config.max_seq_len, d, TR3_RANDOM, emb);
    for (i = 0; i < t->config.n_layers; ++i) {
        const ml_transformer_block* b = &t->blocks[i];
        const f32 attn = xavier_bound_for_test(d, d);

        n = group_add(g, n, b->ln1_gamma, 1, d, TR3_ONE, 0.0f);
        n = group_add(g, n, b->ln1_beta, 1, d, TR3_ZERO, 0.0f);
        n = group_add(g, n, b->w_q.data, d, d, TR3_RANDOM, attn);
        n = group_add(g, n, b->w_k.data, d, d, TR3_RANDOM, attn);
        n = group_add(g, n, b->w_v.data, d, d, TR3_RANDOM, attn);
        n = group_add(g, n, b->w_o.data, d, d, TR3_RANDOM, attn);
        n = group_add(g, n, b->ln2_gamma, 1, d, TR3_ONE, 0.0f);
        n = group_add(g, n, b->ln2_beta, 1, d, TR3_ZERO, 0.0f);
        n = group_add(g, n, b->w_1.data, d, f, TR3_RANDOM, xavier_bound_for_test(d, f));
        n = group_add(g, n, b->b_1, 1, f, TR3_ZERO, 0.0f);
        n = group_add(g, n, b->w_2.data, f, d, TR3_RANDOM, xavier_bound_for_test(f, d));
        n = group_add(g, n, b->b_2, 1, d, TR3_ZERO, 0.0f);
    }
    n = group_add(g, n, t->ln_f_gamma, 1, d, TR3_ONE, 0.0f);
    n = group_add(g, n, t->ln_f_beta, 1, d, TR3_ZERO, 0.0f);
    n = group_add(g, n, t->w_out.data, d, ML_TRANSFORMER_VOCAB_SIZE, TR3_RANDOM,
                  xavier_bound_for_test(d, ML_TRANSFORMER_VOCAB_SIZE));
    n = group_add(g, n, t->b_out, 1, ML_TRANSFORMER_VOCAB_SIZE, TR3_ZERO, 0.0f);
    return n;
}

static size_t group_count(const tr3_group* g) {
    return (size_t)g->rows * (size_t)g->cols;
}

static int mat_shape_is(const mat_t* m, int rows, int cols) {
    return m->data != NULL && m->rows == rows && m->cols == cols;
}

/* Explicit, field-by-field shape check of every group (independent of collect_groups). */
static int shapes_are_exact(const ml_transformer* t, const ml_transformer_config* c) {
    const int d = c->d_model;
    const int f = c->d_ff;
    int i;

    if (t->config.d_model != d || t->config.d_ff != f ||
        t->config.n_layers != c->n_layers || t->config.max_seq_len != c->max_seq_len ||
        t->config.n_heads != c->n_heads ||
        t->blocks == NULL ||
        !mat_shape_is(&t->token_embedding, 256, d) ||
        !mat_shape_is(&t->pos_embedding, c->max_seq_len, d) ||
        t->ln_f_gamma == NULL || t->ln_f_beta == NULL ||
        !mat_shape_is(&t->w_out, d, 256) || t->b_out == NULL) {
        return 0;
    }

    for (i = 0; i < c->n_layers; ++i) {
        const ml_transformer_block* b = &t->blocks[i];

        if (b->ln1_gamma == NULL || b->ln1_beta == NULL ||
            b->ln2_gamma == NULL || b->ln2_beta == NULL ||
            b->b_1 == NULL || b->b_2 == NULL ||
            !mat_shape_is(&b->w_q, d, d) || !mat_shape_is(&b->w_k, d, d) ||
            !mat_shape_is(&b->w_v, d, d) || !mat_shape_is(&b->w_o, d, d) ||
            !mat_shape_is(&b->w_1, d, f) || !mat_shape_is(&b->w_2, f, d)) {
            return 0;
        }
    }

    return 1;
}

static ml_status transformer_test_init_exact_shapes_all_groups(void) {
    size_t c;

    for (c = 0; c < TR3_COUNT_CASES; ++c) {
        const ml_transformer_config* cfg = &k_count_cases[c].config;
        tr3_tracker tracker;
        ml_transformer_allocator alloc;
        ml_transformer t;
        tr3_group groups[TR3_MAX_GROUPS];
        size_t n, i, total = 0u;
        size_t count = 0u;

        tracker_reset(&tracker, TR3_NEVER);
        alloc = tracker_allocator(&tracker);
        ml_transformer_set_empty(&t);

        if (ml_transformer_init_with_allocator(&t, cfg, 7u, &alloc) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        n = collect_groups(&t, groups);
        for (i = 0; i < n && i < TR3_MAX_GROUPS; ++i) {
            total += group_count(&groups[i]);
        }

        if (!shapes_are_exact(&t, cfg) ||
            n > TR3_MAX_GROUPS ||
            total != k_count_cases[c].count ||                  /* groups sum to P, no hidden bias */
            t.param_count != k_count_cases[c].count ||
            ml_transformer_param_count(&t, &count) != ML_STATUS_OK ||
            count != k_count_cases[c].count ||
            tracker.calls != expected_allocations_for_test(cfg) ||
            tracker.live_count != expected_allocations_for_test(cfg) ||
            t.allocator.calloc_fn != tracker_calloc) {
            ml_transformer_free(&t);
            return ML_STATUS_ERROR;
        }

        ml_transformer_free(&t);
        if (!transformer_is_empty_for_test(&t) || tracker.live_count != 0u ||
            tracker.bad_frees != 0u) {
            return ML_STATUS_ERROR;
        }
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_init_constant_groups(void) {
    size_t c;

    for (c = 0; c < TR3_COUNT_CASES; ++c) {
        ml_transformer t;
        tr3_group groups[TR3_MAX_GROUPS];
        size_t n, i, k;

        ml_transformer_set_empty(&t);
        if (ml_transformer_init(&t, &k_count_cases[c].config, 11u) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        n = collect_groups(&t, groups);
        for (i = 0; i < n && i < TR3_MAX_GROUPS; ++i) {
            const f32 expected = groups[i].kind == TR3_ONE ? 1.0f : 0.0f;

            if (groups[i].kind == TR3_RANDOM) {
                continue;
            }
            for (k = 0; k < group_count(&groups[i]); ++k) {
                if (fabs((double)groups[i].data[k] - (double)expected) > TR3_FLOAT_TOLERANCE) {
                    ml_transformer_free(&t);
                    return ML_STATUS_ERROR;
                }
            }
        }

        ml_transformer_free(&t);
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_init_value_ranges(void) {
    size_t c;

    for (c = 0; c < TR3_COUNT_CASES; ++c) {
        ml_transformer t;
        tr3_group groups[TR3_MAX_GROUPS];
        size_t n, i, k;

        ml_transformer_set_empty(&t);
        if (ml_transformer_init(&t, &k_count_cases[c].config, 5u) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        n = collect_groups(&t, groups);
        for (i = 0; i < n && i < TR3_MAX_GROUPS; ++i) {
            if (groups[i].kind != TR3_RANDOM) {
                continue;
            }
            for (k = 0; k < group_count(&groups[i]); ++k) {
                const f32 v = groups[i].data[k];

                /* Uniform on [-bound, bound): finite and strictly below the upper bound. */
                if (!(v >= -groups[i].bound) || !(v < groups[i].bound)) {
                    ml_transformer_free(&t);
                    return ML_STATUS_ERROR;
                }
            }
        }

        ml_transformer_free(&t);
    }

    return ML_STATUS_OK;
}

/* Bitwise comparison of every parameter group of two models; 1 if identical. */
static int models_bitwise_equal(const ml_transformer* a, const ml_transformer* b) {
    tr3_group ga[TR3_MAX_GROUPS];
    tr3_group gb[TR3_MAX_GROUPS];
    size_t na = collect_groups(a, ga);
    size_t nb = collect_groups(b, gb);
    size_t i;

    if (na != nb || na > TR3_MAX_GROUPS) {
        return 0;
    }
    for (i = 0; i < na; ++i) {
        if (group_count(&ga[i]) != group_count(&gb[i]) ||
            memcmp(ga[i].data, gb[i].data, group_count(&ga[i]) * sizeof(f32)) != 0) {
            return 0;
        }
    }
    return 1;
}

static ml_status transformer_test_init_is_deterministic(void) {
    size_t c;

    for (c = 0; c < TR3_COUNT_CASES; ++c) {
        ml_transformer a;
        ml_transformer b;
        ml_transformer other;
        const ml_transformer_config* cfg = &k_count_cases[c].config;
        int same;
        int differs;

        ml_transformer_set_empty(&a);
        ml_transformer_set_empty(&b);
        ml_transformer_set_empty(&other);
        if (ml_transformer_init(&a, cfg, 1234u) != ML_STATUS_OK ||
            ml_transformer_init(&b, cfg, 1234u) != ML_STATUS_OK ||
            ml_transformer_init(&other, cfg, 4321u) != ML_STATUS_OK) {
            ml_transformer_free(&a);
            ml_transformer_free(&b);
            ml_transformer_free(&other);
            return ML_STATUS_ERROR;
        }

        same = models_bitwise_equal(&a, &b);          /* same seed twice: memcmp-equal */
        differs = !models_bitwise_equal(&a, &other);  /* different seed: not equal */

        ml_transformer_free(&a);
        ml_transformer_free(&b);
        ml_transformer_free(&other);
        if (!same || !differs) {
            return ML_STATUS_ERROR;
        }
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_init_seed_changes_every_large_matrix(void) {
    const ml_transformer_config cfg = { 16, 64, 2, 32, 1 };
    ml_transformer a;
    ml_transformer b;
    tr3_group ga[TR3_MAX_GROUPS];
    tr3_group gb[TR3_MAX_GROUPS];
    size_t n, i;
    ml_status status = ML_STATUS_OK;

    ml_transformer_set_empty(&a);
    ml_transformer_set_empty(&b);
    if (ml_transformer_init(&a, &cfg, 1u) != ML_STATUS_OK ||
        ml_transformer_init(&b, &cfg, 2u) != ML_STATUS_OK) {
        ml_transformer_free(&a);
        ml_transformer_free(&b);
        return ML_STATUS_ERROR;
    }

    n = collect_groups(&a, ga);
    if (n != collect_groups(&b, gb) || n > TR3_MAX_GROUPS) {
        status = ML_STATUS_ERROR;
    }
    for (i = 0; status == ML_STATUS_OK && i < n; ++i) {
        if (ga[i].kind == TR3_RANDOM &&
            memcmp(ga[i].data, gb[i].data, group_count(&ga[i]) * sizeof(f32)) == 0) {
            status = ML_STATUS_ERROR; /* a random group ignored the seed */
        }
    }

    ml_transformer_free(&a);
    ml_transformer_free(&b);
    return status;
}

/* Matrices below this many elements are too small for a meaningful sample std. */
#define TR3_MIN_ELEMENTS_FOR_STD 16u

static int group_is_degenerate(const tr3_group* g) {
    const size_t count = group_count(g);
    const double target_std = (double)g->bound / sqrt(3.0); /* std of U[-b, b] */
    double mean = 0.0;
    double var = 0.0;
    int any_nonzero = 0;
    size_t k;
    int r, s;

    for (k = 0; k < count; ++k) {
        mean += (double)g->data[k];
        if (g->data[k] != 0.0f) {
            any_nonzero = 1;
        }
    }
    mean /= (double)count;

    if (!any_nonzero) {
        return 1; /* all-zero matrix */
    }

    for (k = 0; k < count; ++k) {
        const double diff = (double)g->data[k] - mean;
        var += diff * diff;
    }
    var /= (double)count;

    if (count >= TR3_MIN_ELEMENTS_FOR_STD && sqrt(var) < TR3_MIN_STD_FRACTION * target_std) {
        return 1;
    }

    /* Two identical rows (only meaningful for rows of at least two values). */
    if (g->cols >= 2) {
        for (r = 0; r < g->rows; ++r) {
            for (s = r + 1; s < g->rows; ++s) {
                if (memcmp(g->data + (size_t)r * (size_t)g->cols,
                           g->data + (size_t)s * (size_t)g->cols,
                           (size_t)g->cols * sizeof(f32)) == 0) {
                    return 1;
                }
            }
        }
    }

    return 0;
}

static ml_status transformer_test_init_non_degenerate(void) {
    size_t c;

    for (c = 0; c < TR3_COUNT_CASES; ++c) {
        ml_transformer t;
        tr3_group groups[TR3_MAX_GROUPS];
        size_t n, i, j;
        int bad = 0;

        ml_transformer_set_empty(&t);
        if (ml_transformer_init(&t, &k_count_cases[c].config, 99u) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        n = collect_groups(&t, groups);
        for (i = 0; i < n && i < TR3_MAX_GROUPS && !bad; ++i) {
            if (groups[i].kind == TR3_RANDOM && group_is_degenerate(&groups[i])) {
                bad = 1;
            }
        }

        /* Same-shaped random matrices (Q/K/V/O within a block, and across
         * blocks) must not be copies of one another: that would mean the RNG
         * stream was reused instead of advanced. */
        for (i = 0; i < n && i < TR3_MAX_GROUPS && !bad; ++i) {
            for (j = i + 1u; j < n && j < TR3_MAX_GROUPS && !bad; ++j) {
                if (groups[i].kind == TR3_RANDOM && groups[j].kind == TR3_RANDOM &&
                    group_count(&groups[i]) == group_count(&groups[j]) &&
                    group_count(&groups[i]) >= TR3_MIN_ELEMENTS_FOR_STD &&
                    memcmp(groups[i].data, groups[j].data,
                           group_count(&groups[i]) * sizeof(f32)) == 0) {
                    bad = 1;
                }
            }
        }

        ml_transformer_free(&t);
        if (bad) {
            return ML_STATUS_ERROR;
        }
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_init_rejects_invalid_input(void) {
    const ml_transformer_config good = { 4, 16, 2, 8, 1 };
    ml_transformer_config bad;
    ml_transformer t;
    tr3_tracker tracker;
    ml_transformer_allocator alloc;
    ml_transformer_allocator half;
    int field;
    int value;
    static const int bad_values[] = { 0, -1 };

    tracker_reset(&tracker, TR3_NEVER);
    alloc = tracker_allocator(&tracker);

    if (ml_transformer_init(NULL, &good, 1u) != ML_STATUS_INVALID_ARGUMENT) {
        return ML_STATUS_ERROR;
    }

    /* NULL config: rejected, and a garbage-filled model is left empty. */
    memset(&t, 0xAB, sizeof(t));
    if (ml_transformer_init(&t, NULL, 1u) != ML_STATUS_INVALID_ARGUMENT ||
        !transformer_is_empty_for_test(&t)) {
        return ML_STATUS_ERROR;
    }

    for (field = 0; field < 5; ++field) {
        for (value = 0; value < 2; ++value) {
            bad = good;
            switch (field) {
            case 0: bad.d_model = bad_values[value]; break;
            case 1: bad.d_ff = bad_values[value]; break;
            case 2: bad.n_layers = bad_values[value]; break;
            case 3: bad.max_seq_len = bad_values[value]; break;
            default: bad.n_heads = bad_values[value]; break;
            }

            memset(&t, 0xAB, sizeof(t));
            if (ml_transformer_init_with_allocator(&t, &bad, 1u, &alloc) !=
                    ML_STATUS_INVALID_ARGUMENT ||
                !transformer_is_empty_for_test(&t)) {
                return ML_STATUS_ERROR;
            }
        }
    }

    /* Overflowing config: rejected BEFORE any allocation is attempted. */
    bad.d_model = INT_MAX;
    bad.d_ff = INT_MAX;
    bad.n_layers = INT_MAX;
    bad.max_seq_len = INT_MAX;
    memset(&t, 0xAB, sizeof(t));
    if (ml_transformer_init_with_allocator(&t, &bad, 1u, &alloc) != ML_STATUS_INVALID_ARGUMENT ||
        !transformer_is_empty_for_test(&t)) {
        return ML_STATUS_ERROR;
    }

#if SIZE_MAX > 0xFFFFFFFFu
    /* Count fits size_t but its byte size does not (see the bytes-overflow test). */
    bad.d_model = TR3_LARGE_DIM;
    bad.d_ff = 1;
    bad.n_layers = 1;
    bad.max_seq_len = 1;
    memset(&t, 0xAB, sizeof(t));
    if (ml_transformer_init_with_allocator(&t, &bad, 1u, &alloc) != ML_STATUS_INVALID_ARGUMENT ||
        !transformer_is_empty_for_test(&t)) {
        return ML_STATUS_ERROR;
    }
#endif

    /* A hook set with only one function is rejected before allocating. */
    half = alloc;
    half.free_fn = NULL;
    memset(&t, 0xAB, sizeof(t));
    if (ml_transformer_init_with_allocator(&t, &good, 1u, &half) != ML_STATUS_INVALID_ARGUMENT ||
        !transformer_is_empty_for_test(&t)) {
        return ML_STATUS_ERROR;
    }

    return (tracker.calls == 0u && tracker.live_count == 0u) ? ML_STATUS_OK : ML_STATUS_ERROR;
}

static ml_status transformer_test_init_config_may_alias_model(void) {
    ml_transformer t;
    ml_transformer_config expected = { 2, 8, 1, 4, 1 };

    /* config points into the model being initialized: it must be copied before the reset. */
    ml_transformer_set_empty(&t);
    t.config = expected;
    if (ml_transformer_init(&t, &t.config, 3u) != ML_STATUS_OK ||
        !shapes_are_exact(&t, &expected)) {
        ml_transformer_free(&t);
        return ML_STATUS_ERROR;
    }

    ml_transformer_free(&t);
    return ML_STATUS_OK;
}

static ml_status transformer_test_init_partial_allocation_failure(void) {
    static const ml_transformer_config configs[] = {
        { 1, 4, 1, 1, 1 }, { 4, 16, 2, 8, 1 }
    };
    size_t c;

    for (c = 0; c < sizeof(configs) / sizeof(configs[0]); ++c) {
        const size_t total = expected_allocations_for_test(&configs[c]);
        size_t fail_at;

        /* Fail each allocation in turn, including the very first and the very last. */
        for (fail_at = 0; fail_at < total; ++fail_at) {
            tr3_tracker tracker;
            ml_transformer_allocator alloc;
            ml_transformer t;

            tracker_reset(&tracker, fail_at);
            alloc = tracker_allocator(&tracker);
            memset(&t, 0xAB, sizeof(t));

            if (ml_transformer_init_with_allocator(&t, &configs[c], 8u, &alloc) !=
                    ML_STATUS_ERROR ||
                !transformer_is_empty_for_test(&t) ||
                tracker.live_count != 0u ||        /* everything allocated so far was released */
                tracker.bad_frees != 0u ||
                tracker.calls != fail_at + 1u) {   /* and init stopped at the first failure */
                ml_transformer_free(&t);
                return ML_STATUS_ERROR;
            }
        }

        /* One past the last allocation: no failure injected, init succeeds. */
        {
            tr3_tracker tracker;
            ml_transformer_allocator alloc;
            ml_transformer t;

            tracker_reset(&tracker, total);
            alloc = tracker_allocator(&tracker);
            ml_transformer_set_empty(&t);
            if (ml_transformer_init_with_allocator(&t, &configs[c], 8u, &alloc) != ML_STATUS_OK) {
                return ML_STATUS_ERROR;
            }
            ml_transformer_free(&t);
            if (tracker.live_count != 0u || tracker.bad_frees != 0u) {
                return ML_STATUS_ERROR;
            }
        }
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_layernorm_epsilon_constant(void) {
    return fabs((double)ML_TRANSFORMER_LAYERNORM_EPSILON - TR3_EXPECTED_EPSILON) <
                   TR3_EPSILON_TOLERANCE ? ML_STATUS_OK : ML_STATUS_ERROR;
}

/* ---- Function 4: ml_transformer_is_valid ---- */

static ml_status transformer_test_is_valid_accepts_good_and_rejects_non_models(void) {
    size_t c;
    ml_transformer t;
    ml_transformer snapshot;

    for (c = 0; c < TR3_COUNT_CASES; ++c) {
        ml_transformer_set_empty(&t);
        if (ml_transformer_init(&t, &k_count_cases[c].config, 21u) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        /* A valid model is accepted and the check does not modify it. */
        memcpy(&snapshot, &t, sizeof(t)); /* memcpy, not assignment: preserves padding bytes */
        if (!ml_transformer_is_valid(&t) || memcmp(&snapshot, &t, sizeof(t)) != 0) {
            ml_transformer_free(&t);
            return ML_STATUS_ERROR;
        }

        ml_transformer_free(&t);
        if (ml_transformer_is_valid(&t)) { /* freed model is empty again */
            return ML_STATUS_ERROR;
        }
    }

    if (ml_transformer_is_valid(NULL)) {
        return ML_STATUS_ERROR;
    }

    ml_transformer_set_empty(&t);
    if (ml_transformer_is_valid(&t)) { /* the empty state has no parameters */
        return ML_STATUS_ERROR;
    }

    memset(&t, 0xAB, sizeof(t)); /* garbage: negative dimensions */
    if (ml_transformer_is_valid(&t)) {
        return ML_STATUS_ERROR;
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_is_valid_rejects_failed_init(void) {
    const ml_transformer_config good = { 4, 16, 2, 8, 1 };
    tr3_tracker tracker;
    ml_transformer_allocator alloc;
    ml_transformer t;

    tracker_reset(&tracker, 5u);
    alloc = tracker_allocator(&tracker);
    memset(&t, 0xAB, sizeof(t));
    if (ml_transformer_init_with_allocator(&t, &good, 1u, &alloc) != ML_STATUS_ERROR) {
        return ML_STATUS_ERROR;
    }
    return ml_transformer_is_valid(&t) ? ML_STATUS_ERROR : ML_STATUS_OK;
}

typedef struct {
    f32* ptr;
    f32 old;
} tr3_float_undo;

typedef void (*tr3_corrupt_fn)(ml_transformer* t, tr3_float_undo* undo);

static void poison_float(tr3_float_undo* undo, f32* where, f32 bad) {
    undo->ptr = where;
    undo->old = *where;
    *where = bad;
}

static void c_count_plus_one(ml_transformer* t, tr3_float_undo* u) { (void)u; t->param_count += 1u; }
static void c_count_minus_one(ml_transformer* t, tr3_float_undo* u) { (void)u; t->param_count -= 1u; }
static void c_count_zero(ml_transformer* t, tr3_float_undo* u) { (void)u; t->param_count = 0u; }
static void c_d_model_up(ml_transformer* t, tr3_float_undo* u) { (void)u; t->config.d_model += 1; }
static void c_n_layers_up(ml_transformer* t, tr3_float_undo* u) { (void)u; t->config.n_layers += 1; }
static void c_n_layers_down(ml_transformer* t, tr3_float_undo* u) { (void)u; t->config.n_layers -= 1; }
static void c_n_heads_invalid(ml_transformer* t, tr3_float_undo* u) { (void)u; t->config.n_heads = 3; }
static void c_d_ff_zero(ml_transformer* t, tr3_float_undo* u) { (void)u; t->config.d_ff = 0; }
static void c_token_cols(ml_transformer* t, tr3_float_undo* u) { (void)u; t->token_embedding.cols -= 1; }
static void c_pos_rows(ml_transformer* t, tr3_float_undo* u) { (void)u; t->pos_embedding.rows += 1; }
static void c_wk_rows(ml_transformer* t, tr3_float_undo* u) { (void)u; t->blocks[1].w_k.rows -= 1; }
static void c_w1_cols(ml_transformer* t, tr3_float_undo* u) { (void)u; t->blocks[0].w_1.cols += 1; }
static void c_wout_rows(ml_transformer* t, tr3_float_undo* u) { (void)u; t->w_out.rows -= 1; }
static void c_null_blocks(ml_transformer* t, tr3_float_undo* u) { (void)u; t->blocks = NULL; }
static void c_null_token(ml_transformer* t, tr3_float_undo* u) { (void)u; t->token_embedding.data = NULL; }
static void c_null_wv(ml_transformer* t, tr3_float_undo* u) { (void)u; t->blocks[1].w_v.data = NULL; }
static void c_null_lnf_gamma(ml_transformer* t, tr3_float_undo* u) { (void)u; t->ln_f_gamma = NULL; }
static void c_null_bout(ml_transformer* t, tr3_float_undo* u) { (void)u; t->b_out = NULL; }
static void c_null_b1(ml_transformer* t, tr3_float_undo* u) { (void)u; t->blocks[0].b_1 = NULL; }
static void c_null_ln2_beta(ml_transformer* t, tr3_float_undo* u) { (void)u; t->blocks[1].ln2_beta = NULL; }
static void c_alias_wk_wq(ml_transformer* t, tr3_float_undo* u) {
    (void)u;
    t->blocks[0].w_k.data = t->blocks[0].w_q.data;
}
static void c_alias_bout_into_wout(ml_transformer* t, tr3_float_undo* u) {
    (void)u;
    t->b_out = t->w_out.data + 3;
}
static void c_alias_across_blocks(ml_transformer* t, tr3_float_undo* u) {
    (void)u;
    t->blocks[1].ln1_gamma = t->blocks[0].ln1_gamma;
}
static void c_buffer_inside_model_object(ml_transformer* t, tr3_float_undo* u) {
    (void)u;
    t->ln_f_beta = (f32*)(void*)&t->config;
}
static void c_buffer_inside_blocks_array(ml_transformer* t, tr3_float_undo* u) {
    (void)u;
    t->ln_f_gamma = (f32*)(void*)t->blocks;
}
static void c_half_allocator(ml_transformer* t, tr3_float_undo* u) {
    (void)u;
    t->allocator.calloc_fn = tracker_calloc; /* free_fn stays NULL */
}
static void c_nan_in_wk(ml_transformer* t, tr3_float_undo* u) {
    poison_float(u, &t->blocks[1].w_k.data[5], NAN);
}
static void c_nan_last_token_element(ml_transformer* t, tr3_float_undo* u) {
    poison_float(u, &t->token_embedding.data[(size_t)t->token_embedding.rows *
                                             (size_t)t->token_embedding.cols - 1u], NAN);
}
static void c_nan_last_wout_element(ml_transformer* t, tr3_float_undo* u) {
    poison_float(u, &t->w_out.data[(size_t)t->w_out.rows * (size_t)t->w_out.cols - 1u], NAN);
}
static void c_inf_in_b1(ml_transformer* t, tr3_float_undo* u) {
    poison_float(u, &t->blocks[0].b_1[2], INFINITY);
}
static void c_neg_inf_lnf_gamma(ml_transformer* t, tr3_float_undo* u) {
    poison_float(u, &t->ln_f_gamma[0], -INFINITY);
}
static void c_inf_in_pos(ml_transformer* t, tr3_float_undo* u) {
    poison_float(u, &t->pos_embedding.data[0], INFINITY);
}
static void c_nan_in_bout(ml_transformer* t, tr3_float_undo* u) {
    poison_float(u, &t->b_out[ML_TRANSFORMER_VOCAB_SIZE - 1], NAN);
}

typedef struct {
    const char* name;
    tr3_corrupt_fn corrupt;
} tr3_corruption;

static const tr3_corruption k_corruptions[] = {
    { "wrong count (+1)", c_count_plus_one },
    { "wrong count (-1)", c_count_minus_one },
    { "wrong count (0)", c_count_zero },
    { "wrong d_model", c_d_model_up },
    { "n_layers too large", c_n_layers_up },
    { "n_layers too small", c_n_layers_down },
    { "n_heads does not divide d_model", c_n_heads_invalid },
    { "d_ff zero", c_d_ff_zero },
    { "token embedding wrong cols", c_token_cols },
    { "positional embedding wrong rows", c_pos_rows },
    { "w_k wrong rows", c_wk_rows },
    { "w_1 wrong cols", c_w1_cols },
    { "w_out wrong rows", c_wout_rows },
    { "NULL blocks", c_null_blocks },
    { "NULL token embedding", c_null_token },
    { "NULL w_v", c_null_wv },
    { "NULL final gamma", c_null_lnf_gamma },
    { "NULL b_out", c_null_bout },
    { "NULL b_1", c_null_b1 },
    { "NULL ln2 beta", c_null_ln2_beta },
    { "w_k aliases w_q", c_alias_wk_wq },
    { "b_out inside w_out", c_alias_bout_into_wout },
    { "ln1 gamma shared across blocks", c_alias_across_blocks },
    { "buffer inside model object", c_buffer_inside_model_object },
    { "buffer inside blocks array", c_buffer_inside_blocks_array },
    { "half-set allocator", c_half_allocator },
    { "NaN in w_k", c_nan_in_wk },
    { "NaN in last token-embedding element", c_nan_last_token_element },
    { "NaN in last w_out element", c_nan_last_wout_element },
    { "+Inf in b_1", c_inf_in_b1 },
    { "-Inf in final gamma", c_neg_inf_lnf_gamma },
    { "+Inf in positional embedding", c_inf_in_pos },
    { "NaN in last b_out element", c_nan_in_bout },
};

static ml_status transformer_test_is_valid_rejects_every_corruption(void) {
    const ml_transformer_config cfg = { 4, 16, 2, 8, 1 };
    size_t i;

    for (i = 0; i < sizeof(k_corruptions) / sizeof(k_corruptions[0]); ++i) {
        ml_transformer t;
        ml_transformer saved_struct;
        ml_transformer_block saved_blocks[2];
        tr3_float_undo undo = { NULL, 0.0f };
        int rejected;
        int restored_ok;

        ml_transformer_set_empty(&t);
        if (ml_transformer_init(&t, &cfg, 31u) != ML_STATUS_OK) {
            return ML_STATUS_ERROR;
        }

        /* Baseline must be valid, otherwise "rejected" proves nothing. */
        saved_struct = t;
        memcpy(saved_blocks, t.blocks, sizeof(saved_blocks));
        if (!ml_transformer_is_valid(&t)) {
            ml_transformer_free(&t);
            return ML_STATUS_ERROR;
        }

        k_corruptions[i].corrupt(&t, &undo);
        rejected = !ml_transformer_is_valid(&t);

        /* Undo the damage, then the same model must be valid again: the
         * corruption, and nothing else, was the reason for the rejection. */
        if (undo.ptr != NULL) {
            *undo.ptr = undo.old;
        }
        memcpy(saved_struct.blocks, saved_blocks, sizeof(saved_blocks));
        t = saved_struct;
        restored_ok = ml_transformer_is_valid(&t);

        ml_transformer_free(&t);
        if (!rejected || !restored_ok) {
            printf("  is_valid corruption case failed: %s (rejected=%d, restored_ok=%d)\n",
                   k_corruptions[i].name, rejected, restored_ok);
            return ML_STATUS_ERROR;
        }
    }

    return ML_STATUS_OK;
}

/* ---- Function 5: ml_transformer_free ---- */

static ml_status transformer_test_free_releases_everything_and_is_idempotent(void) {
    const ml_transformer_config cfg = { 8, 32, 3, 16, 1 };
    tr3_tracker tracker;
    ml_transformer_allocator alloc;
    ml_transformer t;
    size_t allocations;
    int round;

    tracker_reset(&tracker, TR3_NEVER);
    alloc = tracker_allocator(&tracker);
    ml_transformer_set_empty(&t);
    if (ml_transformer_init_with_allocator(&t, &cfg, 17u, &alloc) != ML_STATUS_OK) {
        return ML_STATUS_ERROR;
    }

    allocations = tracker.calls;
    if (allocations != expected_allocations_for_test(&cfg) || tracker.live_count != allocations) {
        ml_transformer_free(&t);
        return ML_STATUS_ERROR;
    }

    /* First free releases every buffer through the model's own allocator... */
    ml_transformer_free(&t);
    if (!transformer_is_empty_for_test(&t) || tracker.live_count != 0u || tracker.bad_frees != 0u) {
        return ML_STATUS_ERROR;
    }

    /* ...and further frees are harmless no-ops (no double free, no new calls). */
    for (round = 0; round < 3; ++round) {
        ml_transformer_free(&t);
        if (!transformer_is_empty_for_test(&t) || tracker.bad_frees != 0u ||
            tracker.live_count != 0u || tracker.calls != allocations) {
            return ML_STATUS_ERROR;
        }
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_free_default_allocator_and_reuse(void) {
    const ml_transformer_config cfg = { 4, 16, 2, 8, 1 };
    ml_transformer t;
    int round;

    ml_transformer_set_empty(&t);

    /* Free twice on the calloc/free path, then reuse the same struct. */
    for (round = 0; round < 2; ++round) {
        if (ml_transformer_init(&t, &cfg, 40u + (uint32_t)round) != ML_STATUS_OK ||
            !ml_transformer_is_valid(&t)) {
            ml_transformer_free(&t);
            return ML_STATUS_ERROR;
        }
        ml_transformer_free(&t);
        ml_transformer_free(&t);
        if (!transformer_is_empty_for_test(&t) || ml_transformer_is_valid(&t)) {
            return ML_STATUS_ERROR;
        }
    }

    return ML_STATUS_OK;
}

static ml_status transformer_test_free_null_and_empty_are_noops(void) {
    ml_transformer t;
    tr3_tracker tracker;
    ml_transformer_allocator alloc;

    ml_transformer_free(NULL);

    ml_transformer_set_empty(&t);
    ml_transformer_free(&t);
    if (!transformer_is_empty_for_test(&t)) {
        return ML_STATUS_ERROR;
    }

    /* A model left empty by a failed init also frees cleanly, with no stray release. */
    tracker_reset(&tracker, 12u);
    alloc = tracker_allocator(&tracker);
    memset(&t, 0xAB, sizeof(t));
    if (ml_transformer_init_with_allocator(&t, &k_count_cases[4].config, 1u, &alloc) !=
        ML_STATUS_ERROR) {
        return ML_STATUS_ERROR;
    }
    ml_transformer_free(&t);
    ml_transformer_free(&t);

    return (transformer_is_empty_for_test(&t) && tracker.live_count == 0u &&
            tracker.bad_frees == 0u) ? ML_STATUS_OK : ML_STATUS_ERROR;
}

/* ---- Added by the independent TR3 review ---- */

/*
 * Reference oracle for the documented draw order and scales. It is written from the
 * ml_transformer.h contract, not from ml_transformer.c: it seeds its own ml_rng and
 * fills freshly allocated matrices, in the documented order, with the documented
 * bounds, then compares bitwise with what ml_transformer_init produced. Range and
 * deviation checks alone cannot see a swapped draw order (same bounds) or a bound
 * that is a few tens of percent too small.
 */
static int reference_fill_matches(const mat_t* actual, int rows, int cols, ml_rng* rng,
                                  f32 bound) {
    mat_t reference = mat_alloc(rows, cols);
    int same = 0;

    if (reference.data == NULL) {
        return 0;
    }

    if (mat_fill_uniform_random(reference, rng, -bound, bound) == ML_STATUS_OK &&
        actual->data != NULL && actual->rows == rows && actual->cols == cols) {
        same = memcmp(reference.data, actual->data,
                      (size_t)rows * (size_t)cols * sizeof(f32)) == 0;
    }

    mat_free(&reference);
    return same;
}

static int model_matches_reference_stream(const ml_transformer* t, uint32_t seed) {
    const int d = t->config.d_model;
    const int f = t->config.d_ff;
    ml_rng rng;
    int i;

    ml_rng_reset(&rng);
    if (!ml_rng_seed(&rng, seed)) {
        return 0;
    }

    /* Documented order: token embedding, positional embedding, per block
     * w_q, w_k, w_v, w_o, w_1, w_2, then w_out. */
    if (!reference_fill_matches(&t->token_embedding, ML_TRANSFORMER_VOCAB_SIZE, d, &rng,
                                TR3_EMBEDDING_BOUND) ||
        !reference_fill_matches(&t->pos_embedding, t->config.max_seq_len, d, &rng,
                                TR3_EMBEDDING_BOUND)) {
        return 0;
    }

    for (i = 0; i < t->config.n_layers; ++i) {
        const ml_transformer_block* b = &t->blocks[i];

        if (!reference_fill_matches(&b->w_q, d, d, &rng, xavier_bound_for_test(d, d)) ||
            !reference_fill_matches(&b->w_k, d, d, &rng, xavier_bound_for_test(d, d)) ||
            !reference_fill_matches(&b->w_v, d, d, &rng, xavier_bound_for_test(d, d)) ||
            !reference_fill_matches(&b->w_o, d, d, &rng, xavier_bound_for_test(d, d)) ||
            !reference_fill_matches(&b->w_1, d, f, &rng, xavier_bound_for_test(d, f)) ||
            !reference_fill_matches(&b->w_2, f, d, &rng, xavier_bound_for_test(f, d))) {
            return 0;
        }
    }

    return reference_fill_matches(&t->w_out, d, ML_TRANSFORMER_VOCAB_SIZE, &rng,
                                  xavier_bound_for_test(d, ML_TRANSFORMER_VOCAB_SIZE));
}

static ml_status transformer_test_init_matches_documented_draw_order(void) {
    static const uint32_t seeds[] = { 1u, 12345u, 0u };
    size_t c, s;

    for (c = 0; c < TR3_COUNT_CASES; ++c) {
        for (s = 0; s < sizeof(seeds) / sizeof(seeds[0]); ++s) {
            ml_transformer t;
            int matches;

            ml_transformer_set_empty(&t);
            if (ml_transformer_init(&t, &k_count_cases[c].config, seeds[s]) != ML_STATUS_OK) {
                return ML_STATUS_ERROR;
            }
            matches = model_matches_reference_stream(&t, seeds[s]);
            ml_transformer_free(&t);
            if (!matches) {
                return ML_STATUS_ERROR;
            }
        }
    }

    return ML_STATUS_OK;
}

#ifdef _WIN32
/*
 * ml_transformer_is_valid must decide on the parameter count BEFORE it reads the blocks
 * array, because the array has no stored length. A corrupted n_layers that is read past
 * the end of the array is an out-of-bounds read whose result (reject) looks identical
 * to a correct rejection, so output alone cannot prove the ordering. Here the array is
 * placed flush against a PAGE_NOACCESS page: any read of blocks[n_layers_real] faults
 * deterministically and takes the test process down, so a regression cannot pass quietly.
 */
static ml_status transformer_test_is_valid_does_not_read_past_blocks_array(void) {
    const ml_transformer_config cfg = { 4, 16, 2, 8, 1 };
    const size_t blocks_bytes = 2u * sizeof(ml_transformer_block);
    ml_transformer t;
    ml_transformer_block* original;
    ml_transformer_block* edge;
    unsigned char* region;
    SYSTEM_INFO info;
    DWORD previous = 0;
    size_t page;
    int valid_at_edge, rejected_up, rejected_max, restored;

    GetSystemInfo(&info);
    page = (size_t)info.dwPageSize;
    if (blocks_bytes > page) {
        return ML_STATUS_ERROR;
    }

    region = (unsigned char*)VirtualAlloc(NULL, 2u * page, MEM_RESERVE | MEM_COMMIT,
                                          PAGE_READWRITE);
    if (region == NULL) {
        return ML_STATUS_ERROR;
    }
    if (!VirtualProtect(region + page, page, PAGE_NOACCESS, &previous)) {
        VirtualFree(region, 0, MEM_RELEASE);
        return ML_STATUS_ERROR;
    }

    ml_transformer_set_empty(&t);
    if (ml_transformer_init(&t, &cfg, 9u) != ML_STATUS_OK) {
        VirtualFree(region, 0, MEM_RELEASE);
        return ML_STATUS_ERROR;
    }

    /* blocks[1] ends exactly where the inaccessible page begins. */
    original = t.blocks;
    edge = (ml_transformer_block*)(region + page - blocks_bytes);
    memcpy(edge, original, blocks_bytes);
    t.blocks = edge;

    valid_at_edge = ml_transformer_is_valid(&t);   /* reads blocks[0..1] only */
    t.config.n_layers = 3;                          /* count no longer matches: reject early */
    rejected_up = !ml_transformer_is_valid(&t);
    t.config.n_layers = INT_MAX;
    rejected_max = !ml_transformer_is_valid(&t);

    t.config.n_layers = cfg.n_layers;
    t.blocks = original;
    restored = ml_transformer_is_valid(&t);

    ml_transformer_free(&t);
    VirtualFree(region, 0, MEM_RELEASE);

    return (valid_at_edge && rejected_up && rejected_max && restored) ? ML_STATUS_OK
                                                                      : ML_STATUS_ERROR;
}
#else
/* Guard pages need an OS API; this platform path is intentionally not exercised. */
static ml_status transformer_test_is_valid_does_not_read_past_blocks_array(void) {
    return ML_STATUS_OK;
}
#endif

typedef struct {
    const char* name;
    ml_status (*run)(void);
} transformer_test_case;

ml_status ml_run_transformer_lifecycle_tests(void) {
    static const transformer_test_case cases[] = {
        { "set-empty-resets-every-field", transformer_test_set_empty_resets_every_field },
        { "set-empty-null-is-noop", transformer_test_set_empty_null_is_noop },
        { "config-head-dim", transformer_test_config_head_dim },
        { "split-merge-heads-known-answer", transformer_test_split_merge_heads_known_answer },
        { "split-merge-heads-reject-invalid", transformer_test_split_merge_heads_reject_invalid },
        { "count-known-values-and-formula", transformer_test_count_known_values_and_formula },
        { "count-formula-sweep", transformer_test_count_formula_sweep },
        { "count-rejects-invalid-arguments", transformer_test_count_rejects_invalid_arguments },
        { "count-overflow-is-rejected", transformer_test_count_overflow_is_rejected },
        { "bytes-overflow-when-count-fits", transformer_test_bytes_overflow_when_count_fits },
        { "count-and-bytes-at-exact-size-boundaries",
          transformer_test_count_and_bytes_at_exact_size_boundaries },
        { "model-queries-follow-config", transformer_test_model_queries_follow_config },
        { "init-exact-shapes-all-groups", transformer_test_init_exact_shapes_all_groups },
        { "init-constant-groups", transformer_test_init_constant_groups },
        { "init-value-ranges", transformer_test_init_value_ranges },
        { "init-is-deterministic", transformer_test_init_is_deterministic },
        { "init-seed-changes-every-large-matrix", transformer_test_init_seed_changes_every_large_matrix },
        { "init-non-degenerate", transformer_test_init_non_degenerate },
        { "init-rejects-invalid-input", transformer_test_init_rejects_invalid_input },
        { "init-config-may-alias-model", transformer_test_init_config_may_alias_model },
        { "init-partial-allocation-failure", transformer_test_init_partial_allocation_failure },
        { "layernorm-epsilon-constant", transformer_test_layernorm_epsilon_constant },
        { "is-valid-accepts-good-and-rejects-non-models",
          transformer_test_is_valid_accepts_good_and_rejects_non_models },
        { "is-valid-rejects-failed-init", transformer_test_is_valid_rejects_failed_init },
        { "is-valid-rejects-every-corruption", transformer_test_is_valid_rejects_every_corruption },
        { "free-releases-everything-and-is-idempotent",
          transformer_test_free_releases_everything_and_is_idempotent },
        { "free-default-allocator-and-reuse", transformer_test_free_default_allocator_and_reuse },
        { "free-null-and-empty-are-noops", transformer_test_free_null_and_empty_are_noops },
        { "init-matches-documented-draw-order", transformer_test_init_matches_documented_draw_order },
        { "is-valid-does-not-read-past-blocks-array",
          transformer_test_is_valid_does_not_read_past_blocks_array },
    };
    const size_t case_count = sizeof(cases) / sizeof(cases[0]);
    ml_status overall = ML_STATUS_OK;
    size_t i;

    ml_print_separator();
    printf("Running ml_transformer lifecycle tests...\n");
    ml_print_separator();

    /* Run every case so one failure does not hide which others still pass. */
    for (i = 0; i < case_count; ++i) {
        char label[96];
        const ml_status status = cases[i].run();

        (void)snprintf(label, sizeof(label), "ml_transformer %s", cases[i].name);
        ml_print_test_summary(label, status);
        if (status != ML_STATUS_OK) {
            overall = ML_STATUS_ERROR;
        }
    }

    return overall;
}
