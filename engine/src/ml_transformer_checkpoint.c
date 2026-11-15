#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "ml_transformer_checkpoint.h"

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#define CHECKPOINT_ENVELOPE_BYTES 20u
#define CHECKPOINT_PAYLOAD_FIXED_BYTES_V2 148u
#define CHECKPOINT_PAYLOAD_FIXED_BYTES_V3 152u
#define CHECKPOINT_PAYLOAD_FIXED_BYTES_V4 \
    (CHECKPOINT_PAYLOAD_FIXED_BYTES_V3 + ML_TOKENIZER_SERIALIZED_SIZE)
#define CHECKPOINT_PAYLOAD_FIXED_BYTES_V5 \
    (CHECKPOINT_PAYLOAD_FIXED_BYTES_V4 + 4u * sizeof(uint64_t) + \
     sizeof(top_dataset_identity))
#define CHECKPOINT_FLOAT_FORMAT_IEEE754 1u

_Static_assert(sizeof(f32) == 4u, "TEZT requires 32-bit f32");
_Static_assert(sizeof(double) == 8u, "TEZT requires 64-bit double");
_Static_assert(sizeof(uint64_t) == 8u, "TEZT requires 64-bit uint64_t");
_Static_assert(CHECKPOINT_PAYLOAD_FIXED_BYTES_V5 == 272u,
               "TEZT v5 fixed metadata size must remain canonical");
_Static_assert(FLT_RADIX == 2, "TEZT requires binary floating point");

static const unsigned char k_transformer_magic[4] = { 'T', 'E', 'Z', 'T' };

static struct {
    ml_transformer_checkpoint_fault fault;
    size_t occurrence;
    size_t seen;
} g_checkpoint_fault = { ML_TRANSFORMER_CHECKPOINT_FAULT_NONE, 0u, 0u };

void ml_transformer_checkpoint_test_set_fault(
    ml_transformer_checkpoint_fault fault,
    size_t occurrence) {
    g_checkpoint_fault.fault = fault;
    g_checkpoint_fault.occurrence = occurrence;
    g_checkpoint_fault.seen = 0u;
}

void ml_transformer_checkpoint_test_reset_fault(void) {
    ml_transformer_checkpoint_test_set_fault(
        ML_TRANSFORMER_CHECKPOINT_FAULT_NONE, 0u);
}

static int checkpoint_should_fail(ml_transformer_checkpoint_fault fault) {
    if (g_checkpoint_fault.fault != fault) return 0;
    ++g_checkpoint_fault.seen;
    return g_checkpoint_fault.occurrence > 0u &&
           g_checkpoint_fault.seen == g_checkpoint_fault.occurrence;
}

static void* checkpoint_malloc(size_t size) {
    if (checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_ALLOCATE)) return NULL;
    return malloc(size);
}

typedef struct {
    unsigned char* data;
    size_t size;
    size_t position;
} checkpoint_writer;

typedef struct {
    const unsigned char* data;
    size_t size;
    size_t position;
} checkpoint_reader;

typedef struct {
    uint32_t version;
    ml_transformer_config model_config;
    uint32_t optimizer;
    uint64_t completed_steps;
    ml_rng train_rng;
    ml_rng eval_rng;
    int32_t batch;
    int32_t eval_every;
    int32_t save_every;
    uint64_t seed;
    double lr;
    double beta1;
    double beta2;
    double epsilon;
    uint64_t param_count;
    uint64_t dataset_hash;
    uint64_t adam_step;
    uint64_t model_value_count;
    uint64_t adam_value_count;
    ml_tokenizer tokenizer;
    uint64_t dataset_n;
    uint64_t train_n;
    uint64_t validation_n;
    uint64_t test_n;
    top_dataset_identity dataset_identity;
} checkpoint_metadata;

static int checkpoint_tokenizers_equal(const ml_tokenizer* a,
                                       const ml_tokenizer* b) {
    return a != NULL && b != NULL &&
           a->version == b->version && a->kind == b->kind &&
           a->vocab_size == b->vocab_size && a->bos_token == b->bos_token &&
           a->eos_token == b->eos_token && a->pad_token == b->pad_token &&
           a->unk_token == b->unk_token;
}

static uint64_t checkpoint_dataset_hash(const top_dataset* dataset) {
    uint64_t hash = UINT64_C(1469598103934665603);
    size_t i;
    for (i = 0; i < dataset->n; ++i) {
        hash ^= dataset->tokens[i];
        hash *= UINT64_C(1099511628211);
    }
    hash ^= (uint64_t)dataset->n;
    hash *= UINT64_C(1099511628211);
    hash ^= (uint64_t)dataset->train_n;
    hash *= UINT64_C(1099511628211);
    hash ^= (uint64_t)dataset->val_n;
    return hash;
}

static uint32_t checkpoint_crc32c(const unsigned char* data, size_t size) {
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

static int checkpoint_put_bytes(checkpoint_writer* writer,
                                const void* data,
                                size_t size) {
    if (writer == NULL || (size > 0u && data == NULL) ||
        writer->position > writer->size || size > writer->size - writer->position) {
        return 0;
    }
    if (size > 0u) memcpy(writer->data + writer->position, data, size);
    writer->position += size;
    return 1;
}

static int checkpoint_get_bytes(checkpoint_reader* reader, void* data, size_t size) {
    if (reader == NULL || (size > 0u && data == NULL) ||
        reader->position > reader->size || size > reader->size - reader->position) {
        return 0;
    }
    if (size > 0u) memcpy(data, reader->data + reader->position, size);
    reader->position += size;
    return 1;
}

static int checkpoint_put_u32(checkpoint_writer* writer, uint32_t value) {
    unsigned char bytes[4];
    bytes[0] = (unsigned char)value;
    bytes[1] = (unsigned char)(value >> 8u);
    bytes[2] = (unsigned char)(value >> 16u);
    bytes[3] = (unsigned char)(value >> 24u);
    return checkpoint_put_bytes(writer, bytes, sizeof(bytes));
}

static int checkpoint_put_u64(checkpoint_writer* writer, uint64_t value) {
    unsigned char bytes[8];
    unsigned int i;
    for (i = 0u; i < 8u; ++i) bytes[i] = (unsigned char)(value >> (8u * i));
    return checkpoint_put_bytes(writer, bytes, sizeof(bytes));
}

static int checkpoint_get_u32(checkpoint_reader* reader, uint32_t* value) {
    unsigned char bytes[4];
    if (value == NULL || !checkpoint_get_bytes(reader, bytes, sizeof(bytes))) return 0;
    *value = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8u) |
             ((uint32_t)bytes[2] << 16u) | ((uint32_t)bytes[3] << 24u);
    return 1;
}

static int checkpoint_get_u64(checkpoint_reader* reader, uint64_t* value) {
    unsigned char bytes[8];
    uint64_t result = 0u;
    unsigned int i;
    if (value == NULL || !checkpoint_get_bytes(reader, bytes, sizeof(bytes))) return 0;
    for (i = 0u; i < 8u; ++i) result |= (uint64_t)bytes[i] << (8u * i);
    *value = result;
    return 1;
}

static int checkpoint_put_i32(checkpoint_writer* writer, int32_t value) {
    return checkpoint_put_u32(writer, (uint32_t)value);
}

static int checkpoint_get_i32(checkpoint_reader* reader, int32_t* value) {
    uint32_t bits;
    if (value == NULL || !checkpoint_get_u32(reader, &bits)) return 0;
    memcpy(value, &bits, sizeof(bits));
    return 1;
}

static int checkpoint_put_f32(checkpoint_writer* writer, f32 value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return checkpoint_put_u32(writer, bits);
}

static int checkpoint_get_f32(checkpoint_reader* reader, f32* value) {
    uint32_t bits;
    if (value == NULL || !checkpoint_get_u32(reader, &bits)) return 0;
    memcpy(value, &bits, sizeof(bits));
    return 1;
}

static int checkpoint_put_f64(checkpoint_writer* writer, double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return checkpoint_put_u64(writer, bits);
}

static int checkpoint_get_f64(checkpoint_reader* reader, double* value) {
    uint64_t bits;
    if (value == NULL || !checkpoint_get_u64(reader, &bits)) return 0;
    memcpy(value, &bits, sizeof(bits));
    return 1;
}

static int checkpoint_encode_values(checkpoint_writer* writer,
                                    const f32* values,
                                    size_t count) {
    size_t i;
    if (values == NULL && count > 0u) return 0;
    for (i = 0u; i < count; ++i) {
        if (!checkpoint_put_f32(writer, values[i])) return 0;
    }
    return 1;
}

static int checkpoint_decode_values(checkpoint_reader* reader,
                                    f32* values,
                                    size_t count) {
    size_t i;
    if (values == NULL && count > 0u) return 0;
    for (i = 0u; i < count; ++i) {
        if (!checkpoint_get_f32(reader, &values[i])) return 0;
    }
    return 1;
}

static int checkpoint_model_values(checkpoint_writer* writer,
                                   checkpoint_reader* reader,
                                   ml_transformer* model,
                                   int writing) {
    int i;
#define CHECK_VALUES(pointer_, count_) do { \
    int ok_ = writing ? checkpoint_encode_values(writer, (pointer_), (size_t)(count_)) \
                      : checkpoint_decode_values(reader, (pointer_), (size_t)(count_)); \
    if (!ok_) return 0; \
} while (0)
    CHECK_VALUES(model->token_embedding.data,
                 (size_t)model->token_embedding.rows * (size_t)model->token_embedding.cols);
    CHECK_VALUES(model->pos_embedding.data,
                 (size_t)model->pos_embedding.rows * (size_t)model->pos_embedding.cols);
    for (i = 0; i < model->config.n_layers; ++i) {
        ml_transformer_block* b = &model->blocks[i];
        CHECK_VALUES(b->ln1_gamma, model->config.d_model);
        CHECK_VALUES(b->ln1_beta, model->config.d_model);
        CHECK_VALUES(b->w_q.data, (size_t)b->w_q.rows * (size_t)b->w_q.cols);
        CHECK_VALUES(b->w_k.data, (size_t)b->w_k.rows * (size_t)b->w_k.cols);
        CHECK_VALUES(b->w_v.data, (size_t)b->w_v.rows * (size_t)b->w_v.cols);
        CHECK_VALUES(b->w_o.data, (size_t)b->w_o.rows * (size_t)b->w_o.cols);
        CHECK_VALUES(b->ln2_gamma, model->config.d_model);
        CHECK_VALUES(b->ln2_beta, model->config.d_model);
        CHECK_VALUES(b->w_1.data, (size_t)b->w_1.rows * (size_t)b->w_1.cols);
        CHECK_VALUES(b->b_1, model->config.d_ff);
        CHECK_VALUES(b->w_2.data, (size_t)b->w_2.rows * (size_t)b->w_2.cols);
        CHECK_VALUES(b->b_2, model->config.d_model);
    }
    CHECK_VALUES(model->ln_f_gamma, model->config.d_model);
    CHECK_VALUES(model->ln_f_beta, model->config.d_model);
    CHECK_VALUES(model->w_out.data,
                 (size_t)model->w_out.rows * (size_t)model->w_out.cols);
    CHECK_VALUES(model->b_out, ML_TRANSFORMER_VOCAB_SIZE);
#undef CHECK_VALUES
    return 1;
}

static int checkpoint_config_within_limits(const ml_transformer_config* config,
                                           size_t* out_param_count) {
    size_t count;
    if (config == NULL || config->d_model <= 0 ||
        config->d_model > ML_TRANSFORMER_CHECKPOINT_MAX_D_MODEL ||
        config->d_ff <= 0 || config->d_ff > ML_TRANSFORMER_CHECKPOINT_MAX_D_FF ||
        config->n_layers <= 0 ||
        config->n_layers > ML_TRANSFORMER_CHECKPOINT_MAX_LAYERS ||
        config->n_heads <= 0 ||
        config->n_heads > ML_TRANSFORMER_CHECKPOINT_MAX_HEADS ||
        config->d_model % config->n_heads != 0 ||
        config->max_seq_len <= 0 ||
        config->max_seq_len > ML_TRANSFORMER_CHECKPOINT_MAX_SEQUENCE ||
        ml_transformer_config_param_count(config, &count) != ML_STATUS_OK ||
        count > ML_TRANSFORMER_CHECKPOINT_MAX_PARAMETERS) {
        return 0;
    }
    if (out_param_count != NULL) *out_param_count = count;
    return 1;
}

static int checkpoint_model_is_empty(const ml_transformer* model) {
    ml_transformer empty;
    if (model == NULL) return 0;
    memset(&empty, 0, sizeof(empty));
    return memcmp(model, &empty, sizeof(empty)) == 0;
}

static int checkpoint_payload_size(size_t param_count,
                                   uint32_t optimizer,
                                   size_t fixed_bytes,
                                   size_t* out_size) {
    size_t copies;
    size_t value_bytes;
    if (out_size == NULL ||
        (fixed_bytes != CHECKPOINT_PAYLOAD_FIXED_BYTES_V2 &&
         fixed_bytes != CHECKPOINT_PAYLOAD_FIXED_BYTES_V3 &&
         fixed_bytes != CHECKPOINT_PAYLOAD_FIXED_BYTES_V4 &&
         fixed_bytes != CHECKPOINT_PAYLOAD_FIXED_BYTES_V5) ||
        (optimizer != (uint32_t)ML_CLI_OPTIMIZER_SGD &&
         optimizer != (uint32_t)ML_CLI_OPTIMIZER_ADAM)) return 0;
    copies = optimizer == (uint32_t)ML_CLI_OPTIMIZER_ADAM ? 3u : 1u;
    if (param_count > (SIZE_MAX - fixed_bytes) /
                          (copies * sizeof(f32))) return 0;
    value_bytes = param_count * copies * sizeof(f32);
    *out_size = fixed_bytes + value_bytes;
    return *out_size <= ML_TRANSFORMER_CHECKPOINT_MAX_FILE_BYTES -
                            CHECKPOINT_ENVELOPE_BYTES;
}

static int checkpoint_encode_metadata(checkpoint_writer* writer,
                                      const checkpoint_metadata* metadata) {
    uint8_t tokenizer[ML_TOKENIZER_SERIALIZED_SIZE];
    size_t tokenizer_size = 0u;
    if (metadata == NULL ||
        ml_tokenizer_serialize(&metadata->tokenizer, tokenizer,
                               sizeof(tokenizer), &tokenizer_size) != ML_STATUS_OK ||
        tokenizer_size != sizeof(tokenizer)) {
        return 0;
    }
    return checkpoint_put_u32(writer, CHECKPOINT_FLOAT_FORMAT_IEEE754) &&
           checkpoint_put_i32(writer, metadata->model_config.d_model) &&
           checkpoint_put_i32(writer, metadata->model_config.d_ff) &&
           checkpoint_put_i32(writer, metadata->model_config.n_layers) &&
           checkpoint_put_i32(writer, metadata->model_config.n_heads) &&
           checkpoint_put_i32(writer, metadata->model_config.max_seq_len) &&
           checkpoint_put_u32(writer, metadata->optimizer) &&
           checkpoint_put_u64(writer, metadata->completed_steps) &&
           checkpoint_put_u32(writer, metadata->train_rng.state) &&
           checkpoint_put_u32(writer, metadata->train_rng.initial_seed) &&
           checkpoint_put_u32(writer, (uint32_t)metadata->train_rng.is_seeded) &&
           checkpoint_put_u32(writer, metadata->eval_rng.state) &&
           checkpoint_put_u32(writer, metadata->eval_rng.initial_seed) &&
           checkpoint_put_u32(writer, (uint32_t)metadata->eval_rng.is_seeded) &&
           checkpoint_put_i32(writer, metadata->batch) &&
           checkpoint_put_i32(writer, metadata->eval_every) &&
           checkpoint_put_i32(writer, metadata->save_every) &&
           checkpoint_put_u64(writer, metadata->seed) &&
           checkpoint_put_f64(writer, metadata->lr) &&
           checkpoint_put_f64(writer, metadata->beta1) &&
           checkpoint_put_f64(writer, metadata->beta2) &&
           checkpoint_put_f64(writer, metadata->epsilon) &&
           checkpoint_put_u64(writer, metadata->param_count) &&
           checkpoint_put_u64(writer, metadata->dataset_hash) &&
           checkpoint_put_u64(writer, metadata->adam_step) &&
           checkpoint_put_u64(writer, metadata->model_value_count) &&
           checkpoint_put_u64(writer, metadata->adam_value_count) &&
           checkpoint_put_bytes(writer, tokenizer, sizeof(tokenizer)) &&
           checkpoint_put_u64(writer, metadata->dataset_n) &&
           checkpoint_put_u64(writer, metadata->train_n) &&
           checkpoint_put_u64(writer, metadata->validation_n) &&
           checkpoint_put_u64(writer, metadata->test_n) &&
           checkpoint_put_u32(writer, metadata->dataset_identity.version) &&
           checkpoint_put_u32(writer, metadata->dataset_identity.kind) &&
           checkpoint_put_u32(
               writer, metadata->dataset_identity.manifest_format_version) &&
           checkpoint_put_u32(writer,
                              metadata->dataset_identity.filter_version) &&
           checkpoint_put_bytes(writer, metadata->dataset_identity.digest,
                                sizeof(metadata->dataset_identity.digest));
}

static int checkpoint_decode_metadata(checkpoint_reader* reader,
                                      checkpoint_metadata* metadata,
                                      uint32_t version) {
    uint32_t float_format;
    uint32_t train_seeded;
    uint32_t eval_seeded;
    uint8_t tokenizer[ML_TOKENIZER_SERIALIZED_SIZE];
    if (metadata == NULL) return 0;
    memset(metadata, 0, sizeof(*metadata));
    metadata->version = version;
    if (!checkpoint_get_u32(reader, &float_format) ||
        float_format != CHECKPOINT_FLOAT_FORMAT_IEEE754 ||
        !checkpoint_get_i32(reader, &metadata->model_config.d_model) ||
        !checkpoint_get_i32(reader, &metadata->model_config.d_ff) ||
        !checkpoint_get_i32(reader, &metadata->model_config.n_layers)) {
        return 0;
    }
    if (version == ML_TRANSFORMER_CHECKPOINT_VERSION ||
        version == ML_TRANSFORMER_CHECKPOINT_TOKENIZER_VERSION ||
        version == ML_TRANSFORMER_CHECKPOINT_PRETOKENIZER_VERSION) {
        if (!checkpoint_get_i32(reader, &metadata->model_config.n_heads)) return 0;
    } else if (version == ML_TRANSFORMER_CHECKPOINT_LEGACY_VERSION) {
        metadata->model_config.n_heads = 1;
    } else {
        return 0;
    }
    if (!checkpoint_get_i32(reader, &metadata->model_config.max_seq_len) ||
        !checkpoint_get_u32(reader, &metadata->optimizer) ||
        !checkpoint_get_u64(reader, &metadata->completed_steps) ||
        !checkpoint_get_u32(reader, &metadata->train_rng.state) ||
        !checkpoint_get_u32(reader, &metadata->train_rng.initial_seed) ||
        !checkpoint_get_u32(reader, &train_seeded) ||
        !checkpoint_get_u32(reader, &metadata->eval_rng.state) ||
        !checkpoint_get_u32(reader, &metadata->eval_rng.initial_seed) ||
        !checkpoint_get_u32(reader, &eval_seeded) ||
        !checkpoint_get_i32(reader, &metadata->batch) ||
        !checkpoint_get_i32(reader, &metadata->eval_every) ||
        !checkpoint_get_i32(reader, &metadata->save_every) ||
        !checkpoint_get_u64(reader, &metadata->seed) ||
        !checkpoint_get_f64(reader, &metadata->lr) ||
        !checkpoint_get_f64(reader, &metadata->beta1) ||
        !checkpoint_get_f64(reader, &metadata->beta2) ||
        !checkpoint_get_f64(reader, &metadata->epsilon) ||
        !checkpoint_get_u64(reader, &metadata->param_count) ||
        !checkpoint_get_u64(reader, &metadata->dataset_hash) ||
        !checkpoint_get_u64(reader, &metadata->adam_step) ||
        !checkpoint_get_u64(reader, &metadata->model_value_count) ||
        !checkpoint_get_u64(reader, &metadata->adam_value_count) ||
        train_seeded > (uint32_t)INT32_MAX || eval_seeded > (uint32_t)INT32_MAX) {
        return 0;
    }
    metadata->train_rng.is_seeded = (int)train_seeded;
    metadata->eval_rng.is_seeded = (int)eval_seeded;
    if (version == ML_TRANSFORMER_CHECKPOINT_VERSION ||
        version == ML_TRANSFORMER_CHECKPOINT_TOKENIZER_VERSION) {
        if (!checkpoint_get_bytes(reader, tokenizer, sizeof(tokenizer)) ||
            ml_tokenizer_deserialize(&metadata->tokenizer, tokenizer,
                                     sizeof(tokenizer)) != ML_STATUS_OK) {
            return 0;
        }
    } else if (ml_tokenizer_init_byte(&metadata->tokenizer) != ML_STATUS_OK) {
        return 0;
    }
    if (version == ML_TRANSFORMER_CHECKPOINT_VERSION) {
        if (!checkpoint_get_u64(reader, &metadata->dataset_n) ||
            !checkpoint_get_u64(reader, &metadata->train_n) ||
            !checkpoint_get_u64(reader, &metadata->validation_n) ||
            !checkpoint_get_u64(reader, &metadata->test_n) ||
            !checkpoint_get_u32(reader,
                                &metadata->dataset_identity.version) ||
            !checkpoint_get_u32(reader, &metadata->dataset_identity.kind) ||
            !checkpoint_get_u32(
                reader,
                &metadata->dataset_identity.manifest_format_version) ||
            !checkpoint_get_u32(reader,
                                &metadata->dataset_identity.filter_version) ||
            !checkpoint_get_bytes(reader,
                                  metadata->dataset_identity.digest,
                                  sizeof(metadata->dataset_identity.digest)) ||
            !top_dataset_identity_is_valid(&metadata->dataset_identity)) {
            return 0;
        }
    } else {
        top_dataset_identity_set_empty(&metadata->dataset_identity);
    }
    return 1;
}

static char* checkpoint_temp_path(const char* path) {
    size_t length;
    char* result;
    unsigned int attempt;
    if (path == NULL) return NULL;
    length = strlen(path);
    if (length > SIZE_MAX - 32u) return NULL;
    result = (char*)checkpoint_malloc(length + 32u);
    if (result == NULL) return NULL;
    for (attempt = 0u; attempt < 1000u; ++attempt) {
        FILE* probe;
        (void)snprintf(result, length + 32u, "%s.tmp.%u", path, attempt);
        probe = fopen(result, "rb");
        if (probe == NULL) return result;
        (void)fclose(probe);
    }
    free(result);
    return NULL;
}

static int checkpoint_sync_file(FILE* file) {
    if (checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_SYNC)) return 0;
#ifdef _WIN32
    const intptr_t handle = _get_osfhandle(_fileno(file));
    return handle != -1 && FlushFileBuffers((HANDLE)handle) != 0;
#else
    return fsync(fileno(file)) == 0;
#endif
}

static int checkpoint_replace(const char* temporary, const char* destination) {
    if (checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_REPLACE)) return 0;
#ifdef _WIN32
    return MoveFileExA(temporary, destination,
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    int directory;
    int ok;
    char* parent;
    const char* slash;
    size_t length;
    if (rename(temporary, destination) != 0) return 0;
    slash = strrchr(destination, '/');
    if (slash == NULL) {
        parent = (char*)checkpoint_malloc(2u);
        if (parent == NULL) return 0;
        parent[0] = '.'; parent[1] = '\0';
    } else {
        length = (size_t)(slash - destination);
        if (length == 0u) length = 1u;
        parent = (char*)checkpoint_malloc(length + 1u);
        if (parent == NULL) return 0;
        memcpy(parent, destination, length);
        parent[length] = '\0';
    }
    directory = open(parent, O_RDONLY);
    free(parent);
    if (directory < 0) return 0;
    ok = fsync(directory) == 0;
    if (close(directory) != 0) ok = 0;
    return ok;
#endif
}

static int checkpoint_atomic_write(const char* path,
                                   const unsigned char header[16],
                                   const unsigned char* payload,
                                   size_t payload_size,
                                   const unsigned char checksum[4]) {
    char* temporary = checkpoint_temp_path(path);
    FILE* file;
    int ok;
    if (temporary == NULL) return 0;
    file = fopen(temporary, "wb");
    if (file == NULL) {
        free(temporary);
        return 0;
    }
    ok = !checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_WRITE) &&
         fwrite(header, 1u, 16u, file) == 16u &&
         !checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_WRITE) &&
         fwrite(payload, 1u, payload_size, file) == payload_size &&
         !checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_WRITE) &&
         fwrite(checksum, 1u, 4u, file) == 4u &&
         !checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_FLUSH) &&
         fflush(file) == 0 &&
         checkpoint_sync_file(file);
    if (fclose(file) != 0 ||
        checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_CLOSE)) ok = 0;
    if (ok) ok = checkpoint_replace(temporary, path);
    if (!ok) (void)remove(temporary);
    free(temporary);
    return ok;
}

static ml_status checkpoint_read_file(const char* path,
                                      unsigned char** out_data,
                                      size_t* out_size) {
    FILE* file;
    long length;
    unsigned char* data;
    int ok;
    if (path == NULL || out_data == NULL || out_size == NULL) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    file = fopen(path, "rb");
    if (file == NULL) return ML_STATUS_IO_ERROR;
    ok = fseek(file, 0L, SEEK_END) == 0;
    length = ok ? ftell(file) : -1L;
    if (length < 0L || (uint64_t)length > ML_TRANSFORMER_CHECKPOINT_MAX_FILE_BYTES ||
        (size_t)length < CHECKPOINT_ENVELOPE_BYTES || fseek(file, 0L, SEEK_SET) != 0) {
        (void)fclose(file);
        return ML_STATUS_INVALID_STATE;
    }
    data = (unsigned char*)checkpoint_malloc((size_t)length);
    if (data == NULL) {
        (void)fclose(file);
        return ML_STATUS_ERROR;
    }
    if (checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_READ)) {
        if ((size_t)length > 0u) {
            const size_t short_length = (size_t)length - 1u;
            const size_t read_length = fread(data, 1u, short_length, file);
            /* Compare with the full length so the injected short read fails. */
            ok = read_length == (size_t)length && !ferror(file);
        }
    } else {
        ok = fread(data, 1u, (size_t)length, file) == (size_t)length &&
             !ferror(file);
    }
    if (fclose(file) != 0 ||
        checkpoint_should_fail(ML_TRANSFORMER_CHECKPOINT_FAULT_CLOSE)) ok = 0;
    if (!ok) {
        free(data);
        return ML_STATUS_IO_ERROR;
    }
    *out_data = data;
    *out_size = (size_t)length;
    return ML_STATUS_OK;
}

static ml_status checkpoint_decode(const char* path,
                                   checkpoint_metadata* metadata,
                                   ml_transformer* model,
                                   ml_transformer_adam_state* adam) {
    unsigned char* file_data = NULL;
    size_t file_size = 0u;
    checkpoint_reader envelope;
    checkpoint_reader payload;
    unsigned char magic[4];
    uint32_t version;
    uint64_t payload_length;
    uint32_t stored_checksum;
    size_t expected_params;
    size_t expected_payload;
    ml_status status;
    int ok = 0;

    ml_transformer_set_empty(model);
    ml_transformer_adam_set_empty(adam);
    status = checkpoint_read_file(path, &file_data, &file_size);
    if (status != ML_STATUS_OK) return status;
    envelope.data = file_data; envelope.size = file_size; envelope.position = 0u;
    if (!checkpoint_get_bytes(&envelope, magic, sizeof(magic)) ||
        !checkpoint_get_u32(&envelope, &version) ||
        !checkpoint_get_u64(&envelope, &payload_length) ||
        memcmp(magic, k_transformer_magic, sizeof(magic)) != 0 ||
        (version != ML_TRANSFORMER_CHECKPOINT_VERSION &&
         version != ML_TRANSFORMER_CHECKPOINT_TOKENIZER_VERSION &&
         version != ML_TRANSFORMER_CHECKPOINT_PRETOKENIZER_VERSION &&
         version != ML_TRANSFORMER_CHECKPOINT_LEGACY_VERSION) ||
        payload_length > (uint64_t)(ML_TRANSFORMER_CHECKPOINT_MAX_FILE_BYTES -
                                    CHECKPOINT_ENVELOPE_BYTES) ||
        payload_length != (uint64_t)(file_size - CHECKPOINT_ENVELOPE_BYTES)) goto done;
    payload.data = file_data + 16u;
    payload.size = (size_t)payload_length;
    payload.position = 0u;
    envelope.position = 16u + payload.size;
    if (!checkpoint_get_u32(&envelope, &stored_checksum) ||
        stored_checksum != checkpoint_crc32c(payload.data, payload.size)) goto done;
    if (!checkpoint_decode_metadata(&payload, metadata, version) ||
        !checkpoint_config_within_limits(&metadata->model_config, &expected_params) ||
        metadata->param_count != (uint64_t)expected_params ||
        metadata->model_value_count != (uint64_t)expected_params ||
        metadata->adam_value_count !=
            (metadata->optimizer == (uint32_t)ML_CLI_OPTIMIZER_ADAM
                 ? (uint64_t)expected_params * 2u : 0u) ||
        !checkpoint_payload_size(expected_params, metadata->optimizer,
                                  version == ML_TRANSFORMER_CHECKPOINT_LEGACY_VERSION
                                      ? CHECKPOINT_PAYLOAD_FIXED_BYTES_V2
                                      : (version == ML_TRANSFORMER_CHECKPOINT_PRETOKENIZER_VERSION
                                             ? CHECKPOINT_PAYLOAD_FIXED_BYTES_V3
                                             : (version == ML_TRANSFORMER_CHECKPOINT_TOKENIZER_VERSION
                                                    ? CHECKPOINT_PAYLOAD_FIXED_BYTES_V4
                                                    : CHECKPOINT_PAYLOAD_FIXED_BYTES_V5)),
                                 &expected_payload) ||
        expected_payload != payload.size ||
        (version == ML_TRANSFORMER_CHECKPOINT_VERSION &&
         (metadata->dataset_n == 0u || metadata->train_n == 0u ||
          metadata->validation_n == 0u ||
          metadata->train_n >= metadata->dataset_n ||
          metadata->validation_n >
              metadata->dataset_n - metadata->train_n ||
          metadata->test_n != metadata->dataset_n - metadata->train_n -
                                      metadata->validation_n)) ||
        metadata->train_rng.is_seeded != 1 || metadata->train_rng.state == 0u ||
        metadata->train_rng.initial_seed == 0u ||
        metadata->eval_rng.is_seeded != 1 || metadata->eval_rng.state == 0u ||
        metadata->eval_rng.initial_seed == 0u || metadata->batch <= 0 ||
        metadata->seed == 0u || !isfinite(metadata->lr) ||
        !isfinite(metadata->beta1) || !isfinite(metadata->beta2) ||
        !isfinite(metadata->epsilon) ||
        ml_transformer_init(model, &metadata->model_config, 1u) != ML_STATUS_OK ||
        !checkpoint_model_values(NULL, &payload, model, 0)) goto done;
    if (metadata->optimizer == (uint32_t)ML_CLI_OPTIMIZER_ADAM) {
        if (ml_transformer_adam_init(adam, &metadata->model_config) != ML_STATUS_OK ||
            !checkpoint_model_values(NULL, &payload, &adam->first_moment.values, 0) ||
            !checkpoint_model_values(NULL, &payload, &adam->second_moment.values, 0)) {
            goto done;
        }
        adam->step = metadata->adam_step;
    } else if (metadata->adam_step != 0u) {
        goto done;
    }
    ok = payload.position == payload.size && ml_transformer_is_valid(model) &&
         (metadata->optimizer != (uint32_t)ML_CLI_OPTIMIZER_ADAM ||
          ml_transformer_adam_is_valid(adam, model));
done:
    free(file_data);
    if (!ok) {
        ml_transformer_adam_free(adam);
        ml_transformer_free(model);
        return ML_STATUS_INVALID_STATE;
    }
    return ML_STATUS_OK;
}

ml_status ml_transformer_checkpoint_save(
    const ml_transformer_train_context* context,
    const ml_cli_config* config,
    const char* path) {
    checkpoint_metadata metadata;
    checkpoint_writer writer;
    checkpoint_writer header_writer;
    checkpoint_writer checksum_writer;
    unsigned char header[16];
    unsigned char checksum[4];
    unsigned char* payload;
    size_t payload_size;
    uint32_t crc;
    int ok;

    if (context == NULL || config == NULL || path == NULL ||
        !ml_transformer_is_valid(&context->model) ||
        !top_dataset_is_valid(&context->dataset) ||
        !checkpoint_config_within_limits(&context->model.config, NULL) ||
        config->arch != ML_CLI_ARCH_TRANSFORMER || config->batch <= 0 ||
        config->seed == 0u || !isfinite(config->lr) ||
        !isfinite(config->beta1) || !isfinite(config->beta2) ||
        !isfinite(config->eps) || context->train_rng.is_seeded != 1 ||
        context->train_rng.state == 0u || context->train_rng.initial_seed == 0u ||
        context->eval_rng.is_seeded != 1 || context->eval_rng.state == 0u ||
        context->eval_rng.initial_seed == 0u ||
        (config->optimizer == ML_CLI_OPTIMIZER_ADAM &&
         !ml_transformer_adam_is_valid(&context->adam, &context->model)) ||
        !checkpoint_payload_size(context->model.param_count,
                                 (uint32_t)config->optimizer,
                                 CHECKPOINT_PAYLOAD_FIXED_BYTES_V5,
                                 &payload_size)) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    memset(&metadata, 0, sizeof(metadata));
    metadata.model_config = context->model.config;
    metadata.optimizer = (uint32_t)config->optimizer;
    metadata.completed_steps = context->completed_steps;
    metadata.train_rng = context->train_rng;
    metadata.eval_rng = context->eval_rng;
    metadata.batch = config->batch;
    metadata.eval_every = config->eval_every;
    metadata.save_every = config->save_every;
    metadata.seed = (uint64_t)config->seed;
    metadata.lr = config->lr;
    metadata.beta1 = config->beta1;
    metadata.beta2 = config->beta2;
    metadata.epsilon = config->eps;
    metadata.param_count = (uint64_t)context->model.param_count;
    metadata.dataset_hash = checkpoint_dataset_hash(&context->dataset);
    metadata.adam_step = config->optimizer == ML_CLI_OPTIMIZER_ADAM
                             ? context->adam.step : 0u;
    metadata.model_value_count = metadata.param_count;
    metadata.adam_value_count = config->optimizer == ML_CLI_OPTIMIZER_ADAM
                                    ? metadata.param_count * 2u : 0u;
    metadata.tokenizer = context->dataset.tokenizer;
    metadata.dataset_n = (uint64_t)context->dataset.n;
    metadata.train_n = (uint64_t)context->dataset.train_n;
    metadata.validation_n = (uint64_t)context->dataset.val_n;
    metadata.test_n = (uint64_t)context->dataset.test_n;
    metadata.dataset_identity = context->dataset.identity;
    payload = (unsigned char*)checkpoint_malloc(payload_size);
    if (payload == NULL) return ML_STATUS_ERROR;
    writer.data = payload; writer.size = payload_size; writer.position = 0u;
    ok = checkpoint_encode_metadata(&writer, &metadata) &&
         checkpoint_model_values(&writer, NULL,
                                 (ml_transformer*)&context->model, 1);
    if (ok && config->optimizer == ML_CLI_OPTIMIZER_ADAM) {
        ok = checkpoint_model_values(&writer, NULL,
                    (ml_transformer*)&context->adam.first_moment.values, 1) &&
             checkpoint_model_values(&writer, NULL,
                    (ml_transformer*)&context->adam.second_moment.values, 1);
    }
    ok = ok && writer.position == payload_size;
    crc = ok ? checkpoint_crc32c(payload, payload_size) : 0u;
    header_writer.data = header; header_writer.size = sizeof(header);
    header_writer.position = 0u;
    checksum_writer.data = checksum; checksum_writer.size = sizeof(checksum);
    checksum_writer.position = 0u;
    ok = ok && checkpoint_put_bytes(&header_writer, k_transformer_magic, 4u) &&
         checkpoint_put_u32(&header_writer, ML_TRANSFORMER_CHECKPOINT_VERSION) &&
         checkpoint_put_u64(&header_writer, (uint64_t)payload_size) &&
         checkpoint_put_u32(&checksum_writer, crc) &&
         checkpoint_atomic_write(path, header, payload, payload_size, checksum);
    free(payload);
    return ok ? ML_STATUS_OK : ML_STATUS_IO_ERROR;
}

ml_status ml_transformer_checkpoint_load(
    ml_transformer_train_context* context,
    const ml_cli_config* config,
    const char* path) {
    checkpoint_metadata metadata;
    ml_transformer loaded_model;
    ml_transformer_adam_state loaded_adam;
    ml_status status;
    if (context == NULL || config == NULL || path == NULL ||
        !ml_transformer_is_valid(&context->model) ||
        !top_dataset_is_valid(&context->dataset)) return ML_STATUS_INVALID_ARGUMENT;
    status = checkpoint_decode(path, &metadata, &loaded_model, &loaded_adam);
    if (status != ML_STATUS_OK) return status;
    if (memcmp(&metadata.model_config, &context->model.config,
               sizeof(metadata.model_config)) != 0 ||
        metadata.optimizer != (uint32_t)config->optimizer ||
        metadata.batch != config->batch || metadata.eval_every != config->eval_every ||
        metadata.save_every != config->save_every ||
        metadata.seed != (uint64_t)config->seed || metadata.lr != config->lr ||
        metadata.beta1 != config->beta1 || metadata.beta2 != config->beta2 ||
        metadata.epsilon != config->eps ||
        !checkpoint_tokenizers_equal(&metadata.tokenizer,
                                     &context->dataset.tokenizer) ||
        metadata.dataset_hash != checkpoint_dataset_hash(&context->dataset) ||
        (metadata.version == ML_TRANSFORMER_CHECKPOINT_VERSION &&
         (metadata.dataset_n != (uint64_t)context->dataset.n ||
          metadata.train_n != (uint64_t)context->dataset.train_n ||
          metadata.validation_n != (uint64_t)context->dataset.val_n ||
          metadata.test_n != (uint64_t)context->dataset.test_n ||
          !top_dataset_identity_equal(&metadata.dataset_identity,
                                      &context->dataset.identity))) ||
        (metadata.version != ML_TRANSFORMER_CHECKPOINT_VERSION &&
         (context->dataset.test_n != 0u ||
          context->dataset.identity.version != 0u))) {
        ml_transformer_adam_free(&loaded_adam);
        ml_transformer_free(&loaded_model);
        return ML_STATUS_INVALID_STATE;
    }
    ml_transformer_free(&context->model);
    ml_transformer_adam_free(&context->adam);
    context->model = loaded_model;
    context->adam = loaded_adam;
    context->train_rng = metadata.train_rng;
    context->eval_rng = metadata.eval_rng;
    context->completed_steps = metadata.completed_steps;
    return ML_STATUS_OK;
}

ml_status ml_transformer_checkpoint_load_model(ml_transformer* model,
                                               const char* path) {
    checkpoint_metadata metadata;
    ml_transformer loaded;
    ml_transformer_adam_state adam;
    ml_status status;
    if (model == NULL || path == NULL ||
        (!checkpoint_model_is_empty(model) && !ml_transformer_is_valid(model))) {
        return ML_STATUS_INVALID_ARGUMENT;
    }
    status = checkpoint_decode(path, &metadata, &loaded, &adam);
    if (status != ML_STATUS_OK) return status;
    ml_transformer_adam_free(&adam);
    ml_transformer_free(model);
    *model = loaded;
    return ML_STATUS_OK;
}
