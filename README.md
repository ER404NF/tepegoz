# TEPEGOZ C11 AI Engine

TEPEGOZ is a C11-only console byte-level language model engine. Every
piece -- tensor math, forward/backward passes, the training loop,
checkpointing, and sampling -- is written from scratch, with no external
ML libraries.

## Current Stage

The engine has complete, working train -> checkpoint -> infer pipelines for
both the preserved MLP and a decoder-only causal transformer v1:

- Byte-level dataset loading, train/validation split, and batch sampling
- A from-scratch tensor math layer: matmul, bias, ReLU, softmax,
  cross-entropy, embeddings, temperature scaling, top-k filtering, and
  multinomial sampling -- forward and backward passes for all of it
- A single-hidden-layer MLP model and a parallel pre-norm, configurable
  multi-head transformer with learned byte/position embeddings, stacked
  residual blocks, and an incremental per-layer KV cache
- A training loop with periodic validation-loss reporting and checkpointing
- Autoregressive text generation from a saved checkpoint

Run `engine_smoke` for the preserved MS1 through MS7, TR1, TR3, and TR10
baseline. Run the registered `tr11_gate` CTest for the real aggregate TR11
result; it executes the baseline and all focused TR11 targets and prints
`TR11 FINAL RESULT: PASS` only when every component succeeds. TR10 is
owner-approved as of 2026-11-13. TR11 independent-review closure is complete
and was owner-approved on 2026-11-18 based on commit
`53b0cffef62c11ae757f5a6339e7f4ca73a0e876` and hosted run 43927558610;
TR11 Release remains unset. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for design details and the
reasoning behind specific choices (numeric layer scope, checkpoint format,
short-prompt policy, and so on). See [`docs/ROADMAP.md`](docs/ROADMAP.md) for
the preserved MLP baseline, the transformer milestone sequence, current status,
and the acceptance gates for each next stage.

SCALE-0 CPU profiling, checked memory accounting, retention analysis, and the
CUDA-first accelerator ADR were owner-approved on 2026-11-18 for bounded SC1
single-device engineering. The authorized bring-up target is the existing RTX
4060 Laptop GPU with 8 GB VRAM, using USD 0 additional spend, synthetic or
governed fixtures. The separately authorized CUDA 13.4/MSVC toolchain repair
and bounded physical discovery/copy/GEMM checkpoint are now complete.
SCALE-0 Release remains unset; SC1 is in progress, not approved or complete,
and SC2-SC4 remain deferred. Run the Release `scale_profiler` and
`scale_memory_report` executables to reproduce the CPU evidence; see
`docs/SCALE0_OWNER_DECISION_REQUEST.md` for the recorded scope and gates.

SC1 Phase 1 now has a CPU-only-default backend C ABI and deterministic mock
fault backend plus an opt-in isolated CUDA adapter. The boundary covers
explicit backend selection, identity and precision queries, checked buffer
sizing, owned allocation/free, bounded H2D/D2H copies, synchronization,
failure preservation, and row-major FP32 GEMM. CUDA 13.4 physically enumerates
the RTX 4060, completes byte-exact copies, and runs the bounded cuBLASLt known
answer. Phase 4 now also runs byte embedding gather/scatter-add, LayerNorm,
multi-head causal attention forward/backward, and checked residual addition on
the GPU against the CPU oracle. ReLU forward/backward is also physically
verified; requesting CUDA never falls back to CPU. MLP composition, optimizer,
and complete FP32 model integration remain; checked row-wise bias addition is
now verified as an MLP prerequisite. SC1 and Phase 4 are incomplete.
See
`docs/SC1_EXECUTION_PLAN.md`, `docs/SC1_ENVIRONMENT_REPORT.md`, and
`docs/SC1_BACKEND_ABI.md`. This is bounded progress, not SC1 approval.

## Try It

```bash
# Train a tiny model on a text file, checkpointing periodically
engine_runner train --data corpus.txt --ctx 8 --d_embed 16 --h_dim 64 \
    --steps 1000 --eval_every 100 --save_every 200 --ckpt model.bin

# Generate text continuing a prompt from the trained checkpoint
engine_runner infer --ckpt model.bin --prompt "once upon a time" \
    --steps 200 --temp 0.8 --topk 20

# Train and use the transformer path (TEZT checkpoint, distinct from MLP TEZ1)
engine_runner train --arch transformer --data corpus.txt --n_layers 2 \
    --n_heads 4 --d_model 16 --d_ff 64 --max_seq_len 8 --optimizer adam \
    --steps 1000 --eval_every 100 --save_every 200 --ckpt model.tezt
engine_runner infer --arch transformer --ckpt model.tezt --prompt "once" \
    --steps 200 --temp 0.8 --topk 20

# An accepted TEZM selects explicit train/validation/test partitions.
engine_runner train --manifest accepted.tezm --ckpt model.bin --steps 100
engine_runner test --manifest accepted.tezm --ckpt model.bin
```

Run `engine_runner --help` for the full flag list.

## Hard Constraints

- C11 only
- No C++
- No Python runtime
- No external ML libraries
- No pretrained weights
- Console application only

## Build Requirements

- CMake 3.20+
- A C11 compiler
- CLion or command-line CMake

CUDA remains optional. `TEPEGOZ_ENABLE_CUDA=OFF` has no CUDA dependency. The
opt-in backend additionally requires a supported CUDA Toolkit with `nvcc`,
CUDA Runtime, cuBLASLt, and a supported host C++ compiler/SDK.

## CLion Build Steps

1. Open the project folder in CLion.
2. Reload CMake.
3. Build `engine_smoke`.
4. Build `engine_runner`.
5. Run `engine_smoke`.
6. Run `engine_runner`.

## Debug Build

```bash
cmake -S . -B cmake-build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build cmake-build-debug --target engine_smoke
cmake --build cmake-build-debug --target engine_runner
```

For the optional physical CUDA backend:

```bash
cmake -S . -B cmake-build-cuda -DCMAKE_BUILD_TYPE=Debug \
  -DTEPEGOZ_ENABLE_CUDA=ON
cmake --build cmake-build-cuda
ctest --test-dir cmake-build-cuda --output-on-failure
```

On Windows, CUDA-enabled CMake discovers the selected Toolkit's CUDA Runtime
and cuBLASLt DLL directories and applies them to registered CTest children.
Running CTest from a clean shell therefore does not require a manual CUDA
`PATH` edit. Directly launching a CUDA executable outside CTest still requires
normal Windows DLL discovery.

## Checkpoint, inference, and test behavior

Training checkpoints now preserve model weights, optimizer state, both RNG
positions and global progress. Repeating a train invocation with the same data,
shape, seed, optimizer settings, batch size and eval/save cadence resumes exactly;
`--steps` specifies additional steps. Inference reads the same checkpoint.
Model-only legacy files are warm starts with an explicit warning, not exact resume.
New v2 files have CRC-32 corruption detection and a 256 MiB size limit. Their
representation remains platform-native; CRC is not an authenticity mechanism.

Inference output escapes control/non-ASCII bytes as `\xHH` and literal backslashes
as `\\`; use the C generation API to obtain raw bytes. Binary prompts are
supported by `ml_generate_bytes`. Inference context comes from the checkpoint,
so `--ctx` and other training-only flags are rejected.

After building all targets, run `ctest --test-dir cmake-build-debug --output-on-failure`.
The registered tests include `engine_smoke` (28 groups), independently
selectable Transformer training/checkpoint-roundtrip/checkpoint-corruption/
checkpoint-resume/inference entries, `dataset_close_failure`, and
`review_regressions`. Transformer TEZT v5 checkpoints use canonical
little-endian fixed-width fields, IEEE-754 bit encodings, a complete-payload
CRC32C, explicit decode limits, transactional loads, and a CRC32C-protected
tokenizer descriptor and persist exact split sizes plus dataset identity;
unprotected TEZT v1 is rejected. Authenticated v2 files migrate to one head
plus the byte tokenizer, v3 preserves its recorded head count, and v4 preserves
its tokenizer. Training migration from v2-v4 is limited to legacy two-way raw
datasets; model-only inference supports them independently of corpus data.
Successful filesystem sync calls are checked, but physical power-loss
durability has not been certified on a device.

TR11 work preserves the existing byte behavior as explicit tokenizer v1:
token IDs 0..255 map exactly to arbitrary input bytes, with no reserved special
or unknown token. Its canonical `TEZK` descriptor codec is implemented and
tested, and loaded in-memory datasets now carry that identity. Transformer v5
and MLP full-state v3 checkpoints serialize it, and canonical manifest records
carry it. Training accepts exactly one of legacy `--data` or canonical
`--manifest`; no fallback occurs between them. Explicit `test` mode requires a
manifest and existing checkpoint and evaluates only the TEST partition after
complete dataset/checkpoint identity validation. Training-time evaluation
remains isolated to VALIDATION. Inference remains corpus-independent and
validates tokenizer identity from the checkpoint.
The manifest foundation includes a strict streaming SHA-256 implementation for
source identity, exact-duplicate detection, and contamination evidence. Binary
file hashing publishes digest and byte count only after read and close succeed;
manifest records now bind that identity to a non-empty source identifier,
authorization/license evidence, tokenizer, filter version, and explicit train,
validation, or test assignment. Canonical in-memory audits reject duplicate
sources, exact duplicates, cross-split contamination, mixed build identities,
or empty partitions. No production corpus manifest is claimed yet. Dataset
metadata and sampling also support deterministic integer-weighted train/
validation/test partitions without cross-boundary windows. MLP v3 and TEZT v5
training checkpoints persist exact split and manifest identity and reject
incompatible resume. Individual manifest records have a
portable checksummed `TEZR` v1 encoding. The `TEZM` v1 container source-sorts
records canonically and binds the complete accepted manifest with SHA-256;
bounded file save/load now use exclusive same-directory staging, complete
flush/sync/close, atomic replacement, transactional decode, and deterministic
allocation and I/O fault coverage. Validation, duplicate auditing,
serialization order, and identity generation use deterministic O(n log n)
indexed merge passes through the supported 193,397-record limit. Atomic
replacement is the publication commit point: pre-commit failures preserve the
old destination, while post-commit directory-sync uncertainty still returns
publication success because the replacement is already visible. Success does
not certify physical power-loss durability.
Candidate-source policy v1 also streams and reauthenticates each file, applies
stable UTF-8/language/quality/fixed-unsafe-phrase/email-shaped-data and exact/
formatting-only duplicate reasons, protects held-out splits by deterministic
test-validation-train precedence, and reconciles every source and byte. These
conservative rules are reproducible reference filters, not comprehensive
language, safety, privacy, or semantic-similarity classifiers.
Accepted outcomes can now be published as a permutation-independent canonical
manifest and reauthenticated into a train/validation/test `top_dataset` for
bounded experiments. That compatibility adapter streams one source at a time
but caps the final contiguous corpus at 256 MiB. For larger inputs, each
accepted source is an immutable logical shard: a seeded plan gives independent
split-local order and identity, and the correctness sampler chooses only
within-source windows while fully reauthenticating the selected source before
committing output or RNG state. This avoids a corpus-sized copy but is
O(selected-source bytes) per sample. Bounded manifest materialization also carries a
value-only identity consisting of TEZM/filter versions and the exact canonical
TEZM SHA-256; legacy raw-file datasets retain an explicit absent identity.

The registered `cli_manifest_workflow` test exercises accepted-manifest
publication, MLP and transformer train/save/exact-resume/test/infer, and
rejects conflicting inputs, corrupt manifests, and resume under a different
manifest identity. The workflow and aggregate gate execute child programs
directly (`CreateProcess` on Windows, `fork`/`execv`/`waitpid` on POSIX), never
through a command shell.

The TR11 tokenizer gate records a KEEP-BYTE decision. An evaluation-only
304-token byte-fallback pair candidate shortened the fixed English,
multilingual, and arbitrary-byte fixtures by 27.91%, 10.34%, and 1.17%, but its
reference encoder was substantially slower and the fixtures provide no model-
quality or representative-corpus evidence. The candidate is not a supported
manifest/checkpoint tokenizer. See
[`docs/TR11_TOKENIZER_DECISION_2026-11-15.md`](docs/TR11_TOKENIZER_DECISION_2026-11-15.md).
