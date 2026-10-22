# TR3 Execution Plan - Transformer parameter lifecycle

Status: HISTORICAL TR3-A RECORD (this plan was written before any TR3 code and
updated after each parameter-lifecycle function). The expanded End-to-End
Transformer v1 scope was owner-approved on 2026-10-22; Release remains unset.
`docs/ROADMAP.md` owns current status.

Scope: define, allocate, initialize, validate and free transformer parameters.
No forward pass, no CLI wiring. `--arch transformer` keeps printing
`NOT IMPLEMENTED` and exiting 1.

## Baseline evidence (before any TR3 change, 2026-10-06, scratch build `C:\tepegoz-build\tr3`)

- configure exit 0, build exit 0, `grep -ci warning build.log` = 0
- `engine_smoke.exe` exit 0; `Startup tests run: 20`, `passed: 20`, `failed: 0`
- MS1, MS2, MS3-DATA, MS4, MS5, MS6, MS7 `FINAL RESULT: PASS`; `TR1 FINAL RESULT: PASS`
- `ctest`: 3/3 passed (`engine_smoke`, `dataset_close_failure`, `review_regressions`)

## Design (all choices made against ARCHITECTURE.md "Transformer architecture rewrite")

Types (namespace `ml_transformer_*`):

- `ml_transformer_config { int d_model, d_ff, n_layers, max_seq_len; }`
- `ml_transformer_allocator { calloc_fn, free_fn, ctx }`: all-NULL means
  `calloc`/`free`. It exists so tests can inject allocation failure without any
  global state; the struct remembers it so `ml_transformer_free` releases with
  the same allocator that produced the memory.
- `ml_transformer_block`: `ln1_gamma, ln1_beta` (f32*), `w_q, w_k, w_v, w_o`
  (mat_t, d x d, NO bias pointers exist for these), `ln2_gamma, ln2_beta`,
  `w_1` (d x F), `b_1` (F), `w_2` (F x d), `b_2` (d).
- `ml_transformer`: config, `param_count`, `token_embedding` (256 x d),
  `pos_embedding` (S x d), `blocks` (heap array of N blocks), `ln_f_gamma`,
  `ln_f_beta`, `w_out` (d x 256), `b_out` (256), allocator.
- Matrices are stored (in x out) row-major so that `y = x * W`.
- Every buffer is its own allocation: `7 + 12*N` allocations (blocks array 1,
  token/pos 2, 12 per block, final LN gamma/beta, w_out, b_out 4).

Init scales (also to be written into ARCHITECTURE.md): token and positional
embeddings uniform in [-0.02, 0.02); W_Q/W_K/W_V/W_O/W_1/W_2/W_out Xavier
uniform, bound = sqrt(6 / (fan_in + fan_out)), computed in double then narrowed
to f32; LayerNorm gamma = 1, beta = 0; all biases = 0.
RNG: `init` owns a local `ml_rng` seeded with `seed` (0 is remapped by
`ml_rng_seed`; documented). Draw order is fixed: token_embedding,
pos_embedding, then for each block 0..N-1: w_q, w_k, w_v, w_o, w_1, w_2, then
w_out. Gamma/beta/biases consume no draws.

## The five functions, in order

### 1. `ml_transformer_set_empty`
- Contract: NULL is a no-op. Otherwise every field is set to the empty state
  (config 0, param_count 0, blocks NULL, all mats {NULL,0,0}, all pointers
  NULL, allocator all-NULL). Frees nothing.
- Test: fill the struct with 0xAB garbage, call, check every field. Property:
  after set_empty `ml_transformer_is_valid` is 0 (checked once is_valid exists).
- Negative: NULL argument does not crash.
- Fault injection: omit one field reset (`blocks`).

### 2. Parameter count and byte size
- API: `ml_transformer_config_param_count(const config*, size_t*)`,
  `ml_transformer_config_param_bytes(const config*, size_t*)`,
  `ml_transformer_param_count(const ml_transformer*, size_t*)`,
  `ml_transformer_param_bytes(const ml_transformer*, size_t*)`.
- Contract: every dimension must be > 0; every multiply/add is checked
  BEFORE it is performed (helpers `checked_mul`/`checked_add`); bytes =
  count * sizeof(f32) is checked too. Output is written only on success and is
  left unchanged on failure. Failure status `ML_STATUS_INVALID_ARGUMENT`
  (a bad or too-large request is an argument error; allocation failure is
  `ML_STATUS_ERROR`). The model-level queries require the model be non-NULL
  and report the stored count/bytes recomputed from its config.
- Count is computed by summing per-group element counts, independently of the
  closed formula, and the test compares it with the formula and hand values.
- Expected counts (hand-computed from `P = (514+S)d + 256 + N(4d^2+5d+F(2d+1))`,
  cross-checked with shell arithmetic):

| (d, F, N, S) | P | bytes (4P) | allocations (7+12N) |
|---|---|---|---|
| (1, 4, 1, 1) | 792 | 3168 | 19 |
| (2, 8, 1, 4) | 1358 | 5432 | 19 |
| (4, 16, 2, 8) | 2800 | 11200 | 31 |
| (8, 32, 3, 16) | 7016 | 28064 | 43 |
| (16, 64, 2, 32) | 15424 | 61696 | 31 |
| (32, 128, 4, 64) | 69056 | 276224 | 55 |

- Negative tests: each dimension 0, negative, NULL config, NULL output;
  INT_MAX in all four (overflow); a count that fits `size_t` but whose byte size
  does not (guarded to 64-bit `size_t`); output unchanged on failure.
- Fault injection: (a) add a bias term to W_Q in the count; (b) skip one
  overflow check.

### 3. `ml_transformer_init` (+ `ml_transformer_init_with_allocator`)
- Signature: `ml_status ml_transformer_init(ml_transformer*, const config*, uint32_t seed)`.
- Contract: NULL model -> INVALID_ARGUMENT. Model must own no allocations on
  entry (same first-initialization contract as `ml_model_init`); it is placed in
  the empty state first. NULL/invalid config or overflow -> INVALID_ARGUMENT and
  the model is left empty. Allocation failure -> ML_STATUS_ERROR, everything
  already allocated is freed and the model is left empty. Success -> valid,
  fully initialized model.
- Tests: exact shape of every group for all six configs; allocation count equals
  `7+12N`; gamma = 1, beta = 0, biases = 0 within `ML_TR3_TOL = 1e-6`; value
  ranges per class; determinism (`memcmp` of every buffer, same seed twice);
  different seed differs; non-degeneracy (std >= 0.5 * target std, no all-zero
  matrix, no two identical rows); no `w_q`-style bias exists (shape only).
- Negative tests: zero/negative dims, overflow config, NULL model, NULL config,
  injected allocation failure at EVERY allocation index 0..total-1 (model empty
  and tracker reports zero live blocks afterwards).
- Fault injection: skip cleanup on partial failure; plus gamma initialised to 0.

### 4. `ml_transformer_is_valid`
- Contract: returns 1 only if: non-NULL; config dims > 0 and the count
  calculation succeeds and equals the stored `param_count`; `blocks` non-NULL;
  every buffer pointer non-NULL with exact expected shape; allocator pointers
  both NULL or both set; all buffers (and the object itself) pairwise disjoint;
  every value finite. Never modifies the model. Empty model -> 0.
- Tests: valid model -> 1; empty -> 0; NULL -> 0.
- Corruption tests: wrong param_count, wrong shape in one matrix, NULL buffer in
  a block, NULL `blocks`, aliased buffers, NaN in a W_K, +Inf in a bias, -Inf in
  final gamma, wrong n_layers.
- Fault injection: remove the finiteness scan.

### 5. `ml_transformer_free`
- Contract: NULL is a no-op; releases every buffer and the blocks array with the
  struct's allocator and returns to the empty state; idempotent.
- Tests: free twice; free of an empty struct; free after failed init; the
  tracking allocator reports zero live pointers and zero invalid frees.
- Fault injection: do not reset `blocks` after freeing (second free becomes a
  double free that the tracking allocator reports).

## Wiring and files

Create:
- `engine/include/ml_transformer.h`, `engine/src/ml_transformer.c`
- `engine/include/ml_transformer_test.h`, `engine/src/ml_transformer_test.c`
- `docs/TR3_EXECUTION_PLAN.md` (this file)

Change (wiring and docs only):
- `CMakeLists.txt`: add `ml_transformer.c` to `tepegoz_engine`,
  `ml_transformer_test.c` to `engine_smoke`.
- `engine/src/ml_startup_tests.c`: add the 21st suite
  `ml_run_transformer_lifecycle_tests`; baseline accounting for the TR1 gate
  must not count the TR3 suite, and the TR3 gate gets its own baseline status.
- `engine/include/ml_milestone_gate.h`, `engine/src/ml_milestone_gate.c`:
  `ml_print_tr3_completion_gate` (prints counts and byte footprints via the
  real API, `TR3 FINAL RESULT` from real statuses).
- `docs/ROADMAP.md`, `docs/ARCHITECTURE.md`.

No change to MLP files, `TEZ1` code, CLI, runner, or any existing test.
CTest: TR3 runs inside `engine_smoke`, so ctest stays at 3 tests (3/3); no new
ctest entry is registered.

## Ambiguities found and choices recorded

1. Seed passing: the brief lists `seed` with the config; `ml_cli_config.seed`
   is a separate field, so `seed` is a separate `uint32_t` argument (CLI range
   is 1..UINT32_MAX). `init` owns its RNG stream.
2. Non-degeneracy on tiny matrices: a 1x1 matrix has population std 0 by
   definition, and rows of width 1 can coincide by chance. The std check is
   therefore applied only to matrices with at least 16 elements, and the
   identical-rows check only to matrices with at least 2 columns. "Target
   value" is read as the theoretical std of the specified uniform distribution,
   bound / sqrt(3). All matrices are still range-checked and checked for
   all-zero.
3. Epsilon is not a stored parameter; it is exposed as the macro
   `ML_TRANSFORMER_LAYERNORM_EPSILON` (1e-5) for later milestones.
4. Overflow status: INVALID_ARGUMENT (consistent with `ml_model_init`).
5. No size ceiling beyond what `size_t` and the allocator impose; a huge but
   representable config fails with `ML_STATUS_ERROR` from the allocator.
6. ROADMAP section 10 ("Immediate next work") is stale (still describes TR1);
   it will be rewritten as part of the TR3 documentation update. No
   ROADMAP/ARCHITECTURE conflict on any shape, count or init rule was found.

## Progress log

(updated after each function)

- Wiring done with function 1: `ml_transformer.c` in `tepegoz_engine`,
  `ml_transformer_test.c` in `engine_smoke`, 21st startup suite, TR3 gate.
  Startup suites 20 -> 21.
- Function 1 `ml_transformer_set_empty`: DONE. 21/21 suites, 0 warnings.
  Fault injection (dropped `blocks` reset): `set-empty-resets-every-field`
  FAILED, suite 20/21, `TR3 FINAL RESULT: FAIL`, TR1 still PASS. Reverted
  (`cmp` identical to the saved copy), rebuilt, 21/21, TR3 PASS.
- Function 2 count/bytes: DONE. All six configs match the hand-computed table
  and the closed formula; a 4x3x3x3 sweep matches the formula; invalid-dimension,
  NULL, overflow and count-fits-but-bytes-do-not tests pass. Fault injections:
  (a) bias added to the attention count -> `count-known-values-and-formula`,
  `count-formula-sweep`, `bytes-overflow-when-count-fits` (its count oracle) and
  `model-queries-follow-config` FAILED; (b) byte-size overflow check skipped ->
  `bytes-overflow-when-count-fits` FAILED. Both reverted, 21/21, TR3 PASS.
- Function 3 `ml_transformer_init` (+ `_with_allocator`): DONE. Ordering
  deviation: `ml_transformer_free` had to exist for init's failure path and for
  the tests to release models, so its implementation landed with function 3; its
  dedicated tests and fault injection stay in step 5. Tests: exact shapes of
  every group for all six configs (group element counts sum to P, so no hidden
  bias exists), allocation count = 7+12N, constants, value ranges, determinism
  (`memcmp`), seed sensitivity, non-degeneracy, invalid input (rejected with
  zero allocation calls), config aliasing the model, and injected allocation
  failure at every allocation index of two configs. Fault injections:
  (a) cleanup removed from the block-allocation failure path ->
  `init-partial-allocation-failure` FAILED; (b) gamma initialised to 0 ->
  `init-constant-groups` FAILED; (c) every Xavier matrix reseeds the same RNG ->
  `init-seed-changes-every-large-matrix` and `init-non-degenerate` FAILED. All
  reverted (`cmp` identical), 21/21, TR3 PASS.
- Function 4 `ml_transformer_is_valid`: DONE. Tests: valid models accepted (six
  configs, struct bitwise unchanged), empty/NULL/garbage/freed/failed-init
  rejected, and 32 single-fault corruptions (wrong count, wrong dimensions,
  wrong shapes, NULL pointers, aliased buffers, buffers inside the model object
  or blocks array, half-set allocator, NaN/+Inf/-Inf in six different buffers),
  each rejected and then restored and re-accepted. Fault injections:
  (a) finiteness scan removed -> corruption test FAILED at "NaN in w_k";
  (b) pairwise overlap check made vacuous -> FAILED at "w_k aliases w_q". Both
  reverted, 21/21, TR3 PASS. Note: a first attempt at (b) did not compile
  (warning-as-error), so the smoke run used a stale binary; the evidence was
  discarded, the runner script was changed to skip the run on a failed build, and
  (a) and (b) were redone with valid builds.
- Function 5 `ml_transformer_free`: DONE (implementation landed in step 3).
  Tests: releases every buffer through the model's own allocator and a repeated
  free adds no allocator call and no invalid free; default-allocator double free
  plus struct reuse; NULL, empty, and failed-init models free cleanly. Fault
  injections: (a) final reset to empty removed -> detected, but by a process
  crash (smoke exit 127) right after `init-exact-shapes-all-groups` FAILED,
  because every later free then used dangling pointers; (b) release ignores the
  model's allocator -> `init-exact-shapes-all-groups`,
  `init-partial-allocation-failure`, `free-releases-everything-and-is-idempotent`
  and `free-null-and-empty-are-noops` FAILED cleanly; (c) blocks array leaked ->
  the same four tests FAILED cleanly. All reverted (`cmp` identical), 21/21,
  TR3 PASS.

## Final verification (clean scratch build `C:\tepegoz-build\tr3-final2`, 2026-10-06)

- configure exit 0; `cmake --build` (all 45 steps) exit 0; `grep -ci warning build.log` = 0
- `engine_smoke.exe` exit 0; `Startup tests run: 21`, `passed: 21`, `failed: 0`
- `MS1` .. `MS7`, `TR1` and `TR3 FINAL RESULT: PASS`; 24/24 `ml_transformer` cases PASS
- `ctest`: 3/3 (TR3 runs inside `engine_smoke`; no new ctest entry registered)
- `engine_runner train` / `infer` without `--arch`: exit 0, stdout and checkpoint
  bytes identical to the pre-TR3 runner (`cmake-build-debug/engine_runner.exe`,
  built after the last TR2 source change)
- `train --arch transformer` and `infer --arch transformer`: `NOT IMPLEMENTED`, exit 1
- `find engine tools -name '*.cpp' -o -name '*.cc' -o -name '*.hpp' -o -name '*.py'`: nothing
- Existing files changed, byte-level diff vs the pre-edit copies: `CMakeLists.txt`
  (+2 lines), `engine/src/ml_startup_tests.c` (+20, -1: the single replaced line is
  `baseline_failures = tests_failed;`), `engine/include/ml_milestone_gate.h` (+11),
  `engine/src/ml_milestone_gate.c` (+76), and the two docs. No MLP file, no `TEZ1`
  code, no CLI/runner file and no existing test expectation was changed.
- Sanitizers: not run (the CLion MinGW toolchain has no `libasan`/`libubsan`;
  no clang or MSVC `cl` available on PATH). The tracking allocator gives
  leak and double-free evidence for the lifecycle paths instead.
- Self-review fixes made after all functions passed: `ml_transformer_buffer_at`
  now takes a caller-checked `block_slots` instead of multiplying unchecked;
  bare numeric constants in the tests are named; a struct snapshot uses `memcpy`
  (padding-safe); and line endings of two mixed-ending wiring files were
  restored after an editor normalized them (a perl merge keeps unchanged lines
  byte-identical to the originals).

## Independent review (2026-10-06; reviewer is not the implementer; this is not an approval)

Reproduced the baseline from a fresh build (45 steps, 0 warnings; `engine_smoke` exit 0,
21/21, MS1-MS7, TR1 and TR3 PASS; ctest 3/3; `--arch transformer` -> `NOT IMPLEMENTED`,
exit 1). Parameter counts agree four ways (closed formula, group-by-group sum, code,
test constants). Cross-process determinism: identical bytes from separate processes
and between Debug and Release `-O3` builds, for four configs. Init scales measured:
std/theory 0.99-1.00 and max/bound 1.00 for every class.

Mutation testing (32 mutants, scratch tree only): the implementation's suite killed all
but M6, M9, M15, M31 (and the equivalent/boundary M19, M20, M21).
- M6 token/positional draw order swapped, M15 w_q/w_k fill order swapped, M31 Xavier
  bound 29% too small: survived because range and `0.5 x std` checks cannot see them.
  Fixed with test `init-matches-documented-draw-order` (independent reference stream,
  bitwise). All three are now killed.
- M9 `param_count` check moved after the loop that reads `blocks`: survived because the
  out-of-bounds read yields the same "reject". Fixed with
  `is-valid-does-not-read-past-blocks-array` (blocks array flush against a
  `PAGE_NOACCESS` page; Windows only, a stub elsewhere). M9 now crashes in
  `ml_transformer_shapes_are_valid` called from that test (confirmed with gdb).
- Still alive, not fixed (as of the review): M19 (final element-count cross-check replaced
  by `return 1`, equivalent for correct code); M20/M21 (`>` versus `>=` in the static
  `checked_mul`/`checked_add`). **Correction (closure run, below):** the review's reason for
  M20/M21, "the exact boundary is unreachable through the public API", was wrong; both are
  reachable and are now killed by a new test. M19 remains alive and equivalent.

The full review record is `docs/TR3_REVIEW_REPORT.md` (mutant table, equivalent
mutants, the mutant 3 correction, UBSan, residual risks). Mutant 3 in the review brief
("use d_ff instead of d_model for the row count of w_2") is a no-op as written, because
w_2 is already F x d; variants 3b and 3c were run instead (their exact edits were not
preserved).

## Closure of the review's open items (2026-10-06)

Result of the closure run; details and evidence paths are in `docs/TR3_REVIEW_REPORT.md`.
At this historical checkpoint, Approval and Release were unset. The expanded
TR3 was later approved as recorded in the roadmap; Release remains unset.

- UBSan (`-fsanitize=undefined -fsanitize-undefined-trap-on-error`, all targets): the
  earlier note about a pre-existing signed overflow was true and is reproduced. It is
  `ml_timer_test.c:12` (`sink += i`, the sum of 0..199999 exceeds `INT_MAX`), in test code,
  not in TR3. Fixed test-only (unsigned accumulator, comment naming the reproduction); the
  UBSan run was SIGILL before and exit 0 after. The earlier "Sanitizers: not run" line in
  "Final verification" is superseded for UBSan trap mode only; AddressSanitizer is still
  not available and the diagnostic (non-trap) UBSan mode cannot be linked on this toolchain.
- M20/M21: reachable through `ml_transformer_config_param_count`/`_param_bytes`; the new
  test `count-and-bytes-at-exact-size-boundaries` kills both (the suite now has 27 cases).
- Review report written; the review's "see the review report" pointer now has a file behind
  it. Mutant 3 no-op recorded. Five mutants (M22, M24, M28, M29, M30) have no saved log.
- Platform risks: the guard-page test is Windows-only (stub elsewhere); MSVC was not run
  because the Windows SDK headers are missing (`stdio.h` not found); WSL is not installed.
- `docs/ARCHITECTURE.md`: the flagged paragraph had already been brought up to date; only
  the missing TR2 step was added to its sequence.
