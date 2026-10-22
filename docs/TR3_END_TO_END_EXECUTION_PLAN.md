# TR3 End-to-End Transformer v1 execution plan

Status: PASS. Implementation and verification are complete, and the documented
CPU/reference scope was owner-approved on 2026-10-22.
This plan replaces the old interpretation of TR3 as only the parameter
lifecycle. Release remains owner-controlled and unset.

| Dimension | State |
| --- | --- |
| Implementation | COMPLETE |
| Verification | COMPLETE |
| Approval | APPROVED |
| Release | UNSET |

## Baseline (2026-10-19)

- Toolchain: CLion 2024.3.3 bundled CMake 3.30, Ninja, MinGW GCC 13.1.0.
- Fresh Debug configure/build: exit 0/0, 45 steps, zero warnings.
- `engine_smoke`: exit 0, 21/21 startup suites, MS1-MS7 PASS, TR1 PASS.
- Existing lifecycle component: PASS, now named TR3-A only.
- CTest: 3/3.
- MLP train/infer: exit 0/0 from a newly written MLP checkpoint.
- Transformer train/infer: `NOT IMPLEMENTED`, exit 1/1.
- The first configure attempt did not put the bundled MinGW directory on
  `PATH`; its compiler probe failed without a compiler diagnostic. The second
  fresh directory added that directory to `PATH` and produced the evidence
  above. Both scratch directories remain outside the repository.

## Fixed architecture and layouts

Transformer v1 is decoder-only, causal, pre-norm, single-head (`d_head ==
d_model`), byte-vocabulary 256, learned token and absolute-position
embeddings, bias-free Q/K/V/O projections, two biased feedforward projections
with ReLU, two residuals, final LayerNorm, and an untied biased vocabulary
projection. LayerNorm epsilon is `1e-5`.

Token input layout is batch-major `[batch][sequence]`. Every hidden matrix is
row-major `(batch * sequence) x d_model`, row `b * sequence + position`.
Logits use `(batch * sequence) x 256`. Attention probabilities use
`[layer][batch][query_position][key_position]` in row-major order.

## Ordered submilestones and public functions

### TR3-A - parameter lifecycle (verified component)

Existing public contracts remain: `ml_transformer_set_empty`, parameter-count
and byte queries, `ml_transformer_init[_with_allocator]`,
`ml_transformer_is_valid`, and `ml_transformer_free`. Re-audit includes shape,
overflow, deterministic initialization, finite/overlap validity, partial
allocation cleanup, allocator failure at every index, and idempotent free.

### TR3-B - activation/workspace lifecycle

Public type `ml_transformer_workspace` owns all forward activations, attention
probabilities, and backward scratch for one fixed `(model, batch, sequence)`.
It borrows neither input tokens nor model parameters. Public functions, in
order: `ml_transformer_workspace_set_empty`, `_element_count`, `_byte_size`,
`_init`, `_is_valid`, `_reset`, `_free`. Counts and byte sizes are checked
before multiplication. Init accepts only fresh/already-freed storage; every
partial failure returns exact empty state; reset zeros reusable storage; free
is idempotent. Tests: garbage-to-empty, NULL, exact field reset, boundary and
overflow counts, exact shapes, every allocation failure, reuse, stale-data
reset, validity corruption, and double free. Each function receives a targeted
mutation and restored full-suite run.

### TR3-C - complete block forward

Public `ml_transformer_block_forward` consumes one block, a batch-major hidden
matrix, and a valid workspace/layer index. Stages: LN1, Q, K, V, causal
attention independently per batch item, O projection, first residual, LN2,
FF expansion+bias, ReLU, FF projection+bias, second residual. It allocates
nothing and commits output only after validation/computation succeeds. Tests:
all intermediate shapes, tiny known answer, zero-projection identity, strict
future isolation, no cross-batch leakage, reuse identity, unchanged inputs and
parameters, invalid shape/overlap/non-finite rejection, and one mutation per
major stage.

### TR3-D - complete model forward

Public `ml_transformer_forward` performs token embedding, position addition,
all blocks, final LayerNorm, vocabulary projection and bias. It requires
`1 <= sequence <= max_seq_len`, explicit token/output counts, valid model and
matching workspace, and allocates nothing. Tests cover positions, one/multiple
layers, causality at final logits, deterministic finite output, invalid tokens/
shapes/overlap, and mutations of embedding, block iteration, final LN and head.

### TR3-E - complete backward

Public type `ml_transformer_gradients` mirrors every parameter buffer and owns
fresh gradient storage. Lifecycle functions: `_gradients_set_empty`, `_init`,
`_is_valid`, `_zero`, `_free`. `ml_transformer_backward` consumes cached
forward activations and `dlogits`, zeros gradients, and walks the graph in
exact reverse order. It computes output head/bias, final LN, both residual
splits, FF layers/biases/ReLU, LN2, O projection, causal attention, Q/K/V,
LN1, positional embeddings, and token embedding scatter-add. Tests numerically
check every parameter class and input-relevant path on tiny configurations;
repeated token accumulation and both residual branches are explicit. Mutations:
missing residual branch, transpose error, mask error, LN correction error,
embedding overwrite, and skipped group.

### TR3-F - optimizer and training

Public `ml_transformer_adam_state` mirrors parameters with first/second
moments. Lifecycle functions are `_adam_set_empty`, `_init`, `_is_valid`,
`_free`. Updates: `ml_transformer_apply_sgd` and
`ml_transformer_apply_adam`, both transactional and finite-checked. Public
`ml_transformer_train_context` owns dataset, model, gradients, workspace,
optimizer state, independent initialization/train/evaluation RNG state, and
completed step. Public `_train_context_set_empty`, `_train_setup`,
`_train_step`, `_eval_loss`, `_train_run`, `_train_context_free` wire the
real CLI. Tests cover known-answer updates, hyperparameter rejection,
determinism, evaluation-cadence independence, split ownership, a structured
tiny corpus with material loss reduction, and skipped-update/wrong-split/
wrong-optimizer mutations.

### TR3-G - checkpoint and deterministic resume

Transformer checkpoint magic is `TEZT`, version 1, never `TEZ1`. Public
`ml_transformer_checkpoint_save` and `_load` persist architecture, complete
model, optimizer selection/state, completed step, train/eval RNG state, and
training settings needed for exact continuation. Length derivation is checked;
save is same-directory staged then flushed/closed/replaced; load is
transactional; wrong magic/version, truncation, impossible shapes, NaN/Inf,
and trailing data are rejected. Tests include exact round trip, cross-format
rejection, corruption preservation, failed-save preservation, and N versus
K+resume byte-identical model/optimizer/RNG/step plus next batch/update.

### TR3-H - autoregressive inference

Public `ml_transformer_generate_bytes` and text wrapper
`ml_transformer_generate` load `TEZT`, take the trailing prompt window (empty
prompt rejected because byte 0 is not padding), recompute forward each token,
select final-position logits, stably temperature-scale, top-k mask, sample with
a dedicated inference RNG, slide context, and write caller-owned bytes. Tests:
fixed-seed determinism, seed sensitivity, finite positive temperature,
`topk` 0..256, topk=1 argmax, rollover, prompt rules, corrupt/wrong checkpoint,
and proof the MLP path is never called.

### TR3-I - final acceptance

The aggregate gate accepts separate real statuses for TR3-A through TR3-H and
prints `TR3 FINAL RESULT: PASS` only if all are PASS with the MS1-MS7/TR1
baseline. Final clean Debug and Release builds, complete smoke/CTest, CLI
train/save/resume/infer, loss reduction, deterministic resume, causal tests,
gradient checks, and all restored fault injections are required. UBSan trap
mode is attempted; ASan/MSVC/other platforms are recorded as NOT RUN when the
local runtime/toolchain is unavailable. Implementation and Verification may
become COMPLETE and overall TR3 `READY FOR REVIEW`; at that pre-approval gate,
Approval and Release remain UNSET until their separate owner decisions.

## Expected files

- Update: `docs/ROADMAP.md`, `docs/ARCHITECTURE.md`, this plan.
- Update: `engine/include/ml_transformer.h`, `engine/src/ml_transformer.c`,
  `engine/src/ml_transformer_test.c`.
- Add runtime-specific headers/sources/tests only where separation materially
  improves ownership: transformer training, checkpoint, and inference.
- Update wiring: `CMakeLists.txt`, startup test registry, milestone gate, and
  `tools/runner/main.c`.
- MLP implementation and `TEZ1` serialization are not changed.

## Evidence log

Each completed function records: direct tests, validation branches, numerical
check where applicable, strict build result, full smoke result, injected
defect, observed failing test/gate/exit, revert confirmation, and restored
suite result. No submilestone or aggregate status is advanced from source
inspection alone.

- TR3-B workspace empty/size/init/valid/reset/free (2026-10-19): strict
  incremental build exit 0 with zero warnings; runtime cases `workspace-empty`,
  `workspace-sizes`, `workspace-init-reset-free`, and
  `workspace-allocation-failures` passed; full smoke exit 0 with 22/22 suites,
  MS1-MS7/TR1 and TR3-A/TR3-B PASS, aggregate TR3 INCOMPLETE. Allocation
  failure indices 0 and 1 both restored exact empty state with zero live
  allocations. Fault injection set `sequence_length` back to 1 immediately
  after the empty-state memset: build exit 0, smoke exit 1,
  `workspace-empty` and `workspace-allocation-failures` failed, startup failure
  count became 1, and TR3-B reported FAIL. The injected line was removed before
  restored verification.

- TR3-C/TR3-D forward: zero-sublayer identity, causal/future isolation,
  batch isolation, deterministic finite model output and invalid-state cases
  pass. Relaxing the causal boundary together with its softmax/value range made
  both causal suites and gates fail; restoration returned them to PASS.
- TR3-E backward: mirrored gradient lifecycle and finite differences cover
  every parameter class. A dedicated residual-gradient property test detects a
  removed residual branch; the injected defect failed TR3-E and was reverted.
- TR3-F training: SGD and Adam validation/update cases pass and the structured
  corpus test materially reduces loss. Skipping the optimizer update made that
  behavioral test and TR3-F fail; restoration passed.
- TR3-G checkpoint/resume: TEZT round-trip, malformed/trailing rejection and
  uninterrupted-versus-resumed byte identity (including the next update) pass.
  The test exercises evaluation RNG advancement; omitting its restoration made
  exact resume and TR3-G fail, then passed after revert. The persisted identity
  includes dimensions, optimizer/hyperparameters, cadence, seed, dataset hash,
  model, optimizer moments, global step and both RNG streams.
- TR3-H inference: fixed-seed generation, invalid controls, short/trailing
  prompt handling and direct context growth/left-shift rollover pass. Removing
  the left shift failed `context growth and rollover` and TR3-H; restoration
  passed.
- TR3-I final acceptance (2026-10-19): fresh Debug and Release Ninja builds
  each completed 49/49 steps with no warnings. Both ran 28/28 startup suites,
  MS1-MS7/TR1 and TR3-A through TR3-I PASS, `TR3 FINAL RESULT: PASS`, and
  CTest 3/3. A UBSan trap-mode build also completed 49/49 and passed 28/28.
  Real transformer CLI train/save/resume/infer exited 0/0/0; an unwritable
  checkpoint caused exit 1; MLP train/infer remained 0/0. ASan, MSVC, Linux,
  macOS and physical power-loss durability were NOT RUN/NOT PROVEN locally at
  that checkpoint; hosted platform/sanitizer evidence was added later below.

- TR3 release-hardening follow-up (2026-10-21): training-context setup now
  builds a complete replacement before freeing a prior live context; a failed
  replacement preserves ownership, RNG and progress, and a later valid setup
  succeeds. TEZT v2 now uses canonical little-endian fixed-width metadata,
  IEEE-754 bit encodings, a full-payload CRC32C, explicit dimension/parameter/
  file-size limits, and deliberate v1 rejection. Corruption cases cover
  metadata, finite model and optimizer bit flips, valid-checksum NaN/Inf,
  malicious dimensions, truncated envelope/payload, extra bytes and model-only
  destination preservation. Deterministic seams cover allocation, read, write,
  flush, sync, close and replacement failures. Inference stages output and
  reuses a full-window workspace (1 initialization, 11 reuses in the 12-token
  regression). CTest now exposes training, roundtrip, corruption, resume and
  inference independently while retaining the aggregate TR3 gate. The local
  MinGW 13.1 toolchain has no `libasan`. GitHub Actions run 39798450271 passed
  hosted ASan+LSan+UBSan and the Linux GCC/Clang, macOS Clang, Windows MSVC and
  Windows MinGW Debug/Release matrix for commit
  `e82c2ccf1e907594a6e9541375aeddd4db268ac9`. On 2026-10-22, the owner approved
  the documented CPU/reference scope while excluding physical power-loss
  certification. Release, TR10, TR11, SCALE-0 and SC1-SC4 remain unapproved.
