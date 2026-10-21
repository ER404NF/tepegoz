# TEPEGOZ — Coding Agent Brief: TR3 (Transformer Parameter Lifecycle)

You are a coding agent working in the TEPEGOZ repository at `C:\Users\404de\CLionProjects\AI\ML`. Implement milestone TR3 completely, prove it with evidence, check and fix your own work, and report honestly. Keep going until every exit criterion in this brief is met, or a stop condition in section 11 applies.

## 1. Non-negotiable rules

- C11 only (`CMAKE_C_STANDARD 11`, no extensions). No C++, no Python at runtime, no external ML or math libraries, no pretrained weights, console application only.
- Strict warnings: `-Wall -Wextra -Wpedantic -Werror` (GCC) and `/W4 /WX` (MSVC). Zero warnings are required.
- `docs/ROADMAP.md` owns status and ordering. `docs/ARCHITECTURE.md` owns design decisions. If code disagrees with either document, the document wins. If the document is wrong, stop and report.
- Do not change MLP behaviour, the `TEZ1` checkpoint format, CLI defaults, or any existing test's expected value to make something pass. If you believe an existing expectation is wrong, prove it from the contract, explain it in the report, and do not silently edit it.
- Do not implement TR4 or anything beyond TR3. Do not wire transformer training, inference or model creation into the CLI. `--arch transformer` must still print `NOT IMPLEMENTED` and exit 1.
- Do not delete existing `cmake-build-*` directories. Build only in a scratch directory outside the repository.
- Do not commit, push, or set Approval or Release status. You may set Implementation and Verification.
- Never claim the code is "bug-free" or "perfect". Claim only what the checks in section 8 prove, and list the residual risks.

## 2. What is already done (re-verified 2026-10-06 by a fresh rebuild)

- **MS1–MS7 (MLP baseline): PASS.** Engine lifecycle, CLI, byte dataset loading, tensor ops, MLP model with SGD and Adam, training with exact resume, inference.
- **TR0 (architecture contract): PASS.** Approved 2026-08-31.
- **TR1 (tensor primitives): PASS.** In `engine/include/top_tensor.h` and `engine/src/top_tensor.c`: `mat_layernorm_rowwise`, `mat_layernorm_rowwise_backward`, `mat_causal_self_attention` (with `_with_workspace` and `_backward_with_workspace` variants), and softmax backward. Gate line: `TR1 FINAL RESULT: PASS`.
- **TR2 (architecture config and dispatch): PASS.** `ml_cli_arch` enum (`ML_CLI_ARCH_MLP`, `ML_CLI_ARCH_TRANSFORMER`), `--arch mlp|transformer`, shape fields `n_layers`, `d_model`, `d_ff`, `max_seq_len` in `ml_cli_config`, and a dispatch in `tools/runner/main.c` that returns `NOT IMPLEMENTED` with exit 1.
- **Current counts:** `engine_smoke` runs 20 startup suites, all passing. `ctest` runs 3 tests (`engine_smoke`, `dataset_close_failure`, `review_regressions`), all passing.
- **No `ml_transformer` source exists in the tree.** An earlier attempt was removed. It added biases to the Q/K/V/output projections, which the spec forbids. Do not repeat that.

Verified build and test commands (Windows, CLion-bundled toolchain):

```bash
export PATH="/c/Program Files/JetBrains/CLion 2024.3.3/bin/mingw/bin:/c/Program Files/JetBrains/CLion 2024.3.3/bin/cmake/win/x64/bin:/c/Program Files/JetBrains/CLion 2024.3.3/bin/ninja/win/x64:$PATH"
cd /c/Users/404de/CLionProjects/AI/ML
cmake -S . -B /c/tepegoz-build/tr3 -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_C_COMPILER="C:/Program Files/JetBrains/CLion 2024.3.3/bin/mingw/bin/gcc.exe"
cmake --build /c/tepegoz-build/tr3 --target engine_smoke engine_runner dataset_close_failure review_regressions > /c/tepegoz-build/tr3/build.log 2>&1; echo "build exit $?"
cd /c/tepegoz-build/tr3 && ./engine_smoke.exe > smoke.log 2>&1; echo "smoke exit $?"
ctest --output-on-failure
```

## 3. Task: TR3 — Transformer parameter lifecycle

**Objective:** define, allocate, initialize, validate and free transformer parameters, with no forward pass.

**Architecture contract** (read the "Transformer architecture rewrite" section of `docs/ARCHITECTURE.md` in full first):

- Decoder-only, pre-norm, one attention head with `d_head == d_model`, byte vocabulary of 256, learned absolute positions up to `max_seq_len`, `epsilon = 1e-5`, two-layer feedforward with ReLU and biases on both projections, no dropout, untied output matrix with a bias.
- Parameter groups. Notation: `d` = d_model, `F` = d_ff, `N` = n_layers, `S` = max_seq_len. All matrices row-major.
  - token embedding: 256 × d
  - positional embedding: S × d
  - per block, repeated N times: LN1 gamma (d) and beta (d); W_Q, W_K, W_V, W_O, each d × d with **no bias**; LN2 gamma (d) and beta (d); W_1 (d × F) and b_1 (F); W_2 (F × d) and b_2 (d)
  - final LayerNorm gamma (d) and beta (d)
  - output projection W_out (d × 256) and b_out (256)
- **Exact parameter count:** `P = (514 + S)·d + 256 + N·(4d² + 5d + F·(2d + 1))`. Derive it yourself from the groups above and check it against this formula.

**Deliverables, one function at a time, in this order:**

1. `ml_transformer_set_empty`: puts the struct into the valid empty state.
2. Overflow-safe parameter-count and byte-size calculation: checks every multiplication and addition before performing it, and returns an error on overflow.
3. `ml_transformer_init`: allocates and initializes parameters for a config (`d_model`, `d_ff`, `n_layers`, `max_seq_len`, `seed`).
4. `ml_transformer_is_valid`: checks pointers, shape metadata, count consistency, and that every value is finite.
5. `ml_transformer_free`: idempotent; resets the struct to the empty state.

**Contracts:**

- Partial allocation failure frees everything and leaves the valid empty state.
- Free is idempotent and safe to call twice.
- Initialization is deterministic: the same seed and config give bit-identical parameters.
- Every size product is checked before multiplication or allocation.
- Initialization scales are documented per parameter class (section 4).
- The struct owns every buffer. State this in the header.
- Use the engine's existing types: `ml_status`, `f32` for model-facing floats, and `ml_rng` from `engine/include/ml_rng.h` (`ml_rng_seed`, `ml_rng_next_unit_f64`). Read these first.
- New code goes in `engine/include/ml_transformer.h` and `engine/src/ml_transformer.c`, using the `ml_transformer_*` namespace. Add the source to the `tepegoz_engine` list in `CMakeLists.txt`.
- Tests go in `engine/include/ml_transformer_test.h` and `engine/src/ml_transformer_test.c`, wired the same way as existing suites (see `engine/src/ml_startup_tests.c`, `engine/src/ml_milestone_gate.c`, and the `engine_smoke` list in `CMakeLists.txt`). This adds one startup suite, so the expected count becomes 21. State this in the report.

**Exit criteria (all required):**

- Exact-shape tests for every parameter group.
- Parameter count matches the formula for all six configs in section 4.
- Deterministic initialization: same seed twice gives bitwise-equal parameters (`memcmp`); a different seed gives different parameters.
- Non-degeneracy checks (section 4).
- Negative tests: zero or invalid dimensions, overflow, NULL arguments, injected partial allocation failure, validity corruption (wrong count, NaN or Inf), double free.
- Parameter count and byte footprint are queryable from the API, and the milestone gate prints them.
- Baseline regression gate (section 8) passes.
- The gate prints `TR3 FINAL RESULT: PASS` from real test results. It must not be hard-coded.

## 4. Parameters (set these; change one only with a written reason in the report)

| Parameter | Value |
|---|---|
| Count-check configs (d_model, d_ff, n_layers, max_seq_len) | (1,4,1,1), (2,8,1,4), (4,16,2,8), (8,32,3,16), (16,64,2,32), (32,128,4,64) |
| Vocabulary size | 256, fixed |
| Epsilon | 1e-5, fixed by ARCHITECTURE |
| Init: token and positional embeddings | uniform in [-0.02, 0.02] |
| Init: W_Q, W_K, W_V, W_O, W_1, W_2, W_out | Xavier uniform, bound = sqrt(6 / (fan_in + fan_out)) |
| Init: LayerNorm gamma / beta | 1.0 / 0.0 |
| Init: all biases | 0.0 |
| Non-degeneracy | each randomly initialized matrix has standard deviation ≥ 0.5 × its target value; no two rows identical; no all-zero matrix |
| Float tolerance for known values | absolute 1e-6, as a named constant |
| Determinism check | bitwise equality (`memcmp`) |
| Maximum fix attempts for one failing check | 3 |
| Fault injection | at least one per deliverable function (five in total) |
| Startup suites | 20 → 21 |

If `ARCHITECTURE.md` already gives a different init scale, the document wins. Use the table value only where no document specifies one.

## 5. Step 1: Orient (no code yet)

Read these in order and note any conflicts:

1. `docs/ROADMAP.md`: sections 1–4 and 9, plus section 7, TR3.
2. `docs/ARCHITECTURE.md`: "Transformer architecture rewrite" and "Numeric layers".
3. `engine/include/top_tensor.h`, `engine/include/ml_rng.h`, `engine/include/ml_status.h`, `engine/include/ml_model.h` (for the existing ownership pattern).
4. `engine/src/ml_model.c` (empty, init and free pattern), `engine/src/ml_startup_tests.c`, `engine/src/ml_milestone_gate.c`, and `CMakeLists.txt`.

Then run the baseline from section 2 once and record the build status, smoke exit code, suite count and `TR1 FINAL RESULT`. This is your starting evidence.

## 6. Step 2: Plan (write it down before coding)

Create `docs/TR3_EXECUTION_PLAN.md` containing:

- The five functions in order. For each: contract (inputs, outputs, failure state, whether output is overwritten or left unchanged on failure), the known-answer or property test, the negative tests, and the fault injection you will run.
- The exact expected parameter count for each of the six configs, computed by hand from the formula before you write code.
- The list of files you will create or change.
- Any ambiguity found during orientation. If an ambiguity blocks a function, stop there (section 11). Otherwise choose the option most consistent with `ARCHITECTURE.md` and record the choice.

Then proceed.

## 7. Step 3: Execute, one function at a time

For each of the five functions, in order, finish all of these before starting the next:

1. Write the contract as a comment in the header.
2. Add the declaration and the smallest implementation that meets it.
3. Add a known-answer or property test.
4. Add a negative test for each validation branch the function owns.
6. Build with strict flags and confirm zero warnings.
7. Run the directly relevant test, then the full `engine_smoke`.
8. Run one targeted fault injection in this function (examples: off-by-one in the count, a bias added where none belongs, the overflow check skipped, no reset on partial failure). Confirm the intended test fails, and record the test name and output.
9. Revert the fault, rebuild, rerun the full suite, update `docs/TR3_EXECUTION_PLAN.md`, then start the next function.

(Step 5 of the roadmap procedure, the numerical gradient check, does not apply to TR3 because it has no differentiable math.)

## 8. Step 4: Global verification checklist

Run every item from a clean scratch build at the end. Each must pass, and you must record the exact output.

- [ ] Clean configure and build of all targets. Zero warnings: `grep -ci warning build.log` returns 0.
- [ ] `engine_smoke.exe` exits 0.
- [ ] Startup suites: 21 run, 21 passed, 0 failed.
- [ ] MS1 through MS7 each print PASS.
- [ ] `TR1 FINAL RESULT: PASS` (unchanged).
- [ ] `TR3 FINAL RESULT: PASS`, printed from real results.
- [ ] `ctest --output-on-failure` passes. State whether you registered the TR3 test with ctest (3/3 or 4/4).
- [ ] `engine_runner train` and `engine_runner infer` with no `--arch` flag behave as before. Run the same small train and infer as the baseline; both exit 0.
- [ ] `engine_runner train --arch transformer ...` still prints `NOT IMPLEMENTED` and exits 1.
- [ ] No C++ or Python files and no new dependencies: `find engine tools -name '*.cpp' -o -name '*.cc' -o -name '*.hpp' -o -name '*.py'` returns nothing.
- [ ] Parameter count matches the formula for all six configs.
- [ ] Each of the five functions has at least one fault injection, with a recorded failing test and a reverted fix.
- [ ] The changed-file list matches the plan. No edits to MLP files, `TEZ1` code, or unrelated tests, except the wiring needed for the new suite.
- [ ] `docs/ROADMAP.md` updated: TR3 Implementation and Verification filled in; status `READY FOR REVIEW` (not PASS, since approval belongs to the owner); the "Immediate next work" section and the status date brought up to date.
- [ ] `docs/ARCHITECTURE.md` contains the per-class init scales and the ownership note.
- [ ] Optional, if the toolchain supports it, otherwise write "not run": an AddressSanitizer or UBSan build of `engine_smoke` with no reports.

## 9. Step 5: Check, fix, and redo until done

After each function, and again after the full checklist:

1. Read the output carefully. Find the first failing check, not the loudest one.
2. Find the root cause in the code. Do not weaken the test. State the cause in one sentence.
3. Make the smallest fix. Rebuild with strict flags. Rerun the relevant test, then the full `engine_smoke`, then the checklist item.
4. Repeat. If the same check fails three times after three different fixes, stop work on that function, record the attempts, and escalate (section 11).
5. After the last change, rerun the whole checklist from a clean build. A check that passed before a later code change does not count. Rerun everything the change could affect.

**Self-review pass** (once every check passes): reread the whole diff as a reviewer. Look for these common mistakes:

- a multiplication or addition performed before its overflow check
- a failure path that leaves a half-built struct or leaks a buffer
- a free that is not idempotent or does not reset its pointers
- parameters read before validation
- RNG draws in a different order between runs, which breaks determinism
- off-by-one offsets between parameter groups
- a bias on a projection the spec says is bias-free
- a tolerance written as a bare number instead of a named constant
- a NaN or Inf that can enter a parameter without being rejected
- a `static` or global that lets two instances share state
- unused variables or functions hidden behind `#ifdef`
- header comments that no longer match the implementation
- debug prints or temporary files left behind

Then rerun the full checklist one last time.

## 10. Step 6: Report

Your final message must contain:

1. Status table for TR3: Implementation, Verification, Approval, Release. Leave Approval and Release for the owner.
2. Files created and changed, with paths.
3. Startup suite count before and after, with the exact exit codes and final gate lines.
4. Fault-injection table: function, injected defect, failing test, and whether the fix was reverted and the suite passed again.
5. The section 8 checklist, with each item marked pass, fail or not run, and the evidence for it.
6. Decisions taken where the documents were silent, with reasons.
7. Residual risks and anything not verified (for example, sanitizers not run, other platforms not tested).
8. Every existing test expectation you changed, with proof. The expected number is zero.

## 11. Stop and escalate (do not guess) when

- `ARCHITECTURE.md` and `ROADMAP.md` conflict on a shape, count or init rule, and the choice would change results.
- A baseline gate regresses (MS1–MS7, TR1, or the smoke suite count) and you cannot fix it within the retry budget.
- Finishing TR3 would require changing the MLP checkpoint format, adding C++ or a new dependency, or building TR4+ features.
- The project cannot be built with the section 2 commands.

When blocked, write down what you have, mark the blocked part clearly, and finish every part that does not depend on it.
