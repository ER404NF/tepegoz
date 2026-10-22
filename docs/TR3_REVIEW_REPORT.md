# TR3 independent review report

Status: historical evidence record for the owner's TR3 approval decision. This
report did not itself grant approval or set Release. The expanded End-to-End
Transformer v1 scope was later owner-approved on 2026-10-22; Release remains
unset. `docs/ROADMAP.md` owns current status.

- Independent review: 2026-10-06 (reviewer is not the implementer).
- Closure of the review's open items: 2026-10-06 (this report's final sections).
- Scratch directories and logs live under `C:\tepegoz-build\` (outside the
  repository, not versioned, may be deleted). Paths are given so the evidence
  can be located while they exist.

## 1. Baseline (reproduced from a clean build before any closure change)

Build directory `C:\tepegoz-build\tr3-close`, GCC 13.1.0 (CLion MinGW), Debug,
`-Wall -Wextra -Wpedantic -Werror`.

| Check | Result |
|---|---|
| configure / build | exit 0 / exit 0, 45 steps, 0 warnings |
| `engine_smoke` | exit 0 |
| startup suites | 21 run, 21 passed, 0 failed |
| gates | MS1-MS7, TR1, TR3 `FINAL RESULT: PASS` |
| `ml_transformer` cases | 26 PASS, 0 FAIL |
| ctest | 3/3 passed |
| `engine_runner train --arch transformer` | exit 1, `train summary: NOT IMPLEMENTED` |
| `engine_runner train` / `infer` without `--arch` | exit 0, `PASS`, checkpoint saved |

Identical to the figures the review recorded.

## 2. Mutation testing

The review ran mutants against a scratch copy of the source (never the
repository). What is and is not preserved:

- Saved logs (`C:\tepegoz-build\review-mutants\m<N>.smoke.log`) exist for 26 of
  the 32 numbered mutants, plus the variants 3b and 3c.
- **No log was saved for M22, M24, M28, M29 and M30**, and M3 itself was a no-op
  (section 4). For M22, M24, M28, M29 and M30 the only record is the plan's
  sentence that the suite killed everything except the listed survivors; this
  report cannot independently confirm those five.
- **The mutation definitions were not saved** (no script, patch or diff). The
  "What it changes" column is filled only where the plan text states it; it
  is "not preserved" otherwise. The killing test is taken from the first
  `summary: FAIL` line of the saved log.
- The saved logs are from runs of the 26-case suite (after the review added two
  tests). For M6, M15, M31 and M9 the fact that they first survived the
  24-case suite comes from the plan text, not from a preserved log.

| Mutant | What it changes | Evidence (saved log) | Result | Fixed |
|---|---|---|---|---|
| M1 | not preserved | `count-known-values-and-formula` | killed | n/a |
| M2 | not preserved | `count-known-values-and-formula` | killed | n/a |
| M3 | "d_ff instead of d_model for w_2 rows" | none | no-op as written (section 4) | n/a |
| M3b | variant of M3 (definition not preserved) | `is-valid-accepts-good-and-rejects-non-models` | killed | n/a |
| M3c | variant of M3 (definition not preserved) | `is-valid-rejects-every-corruption` | killed | n/a |
| M4 | not preserved | `init-constant-groups` | killed | n/a |
| M5 | not preserved | `init-value-ranges` | killed | n/a |
| M6 | token / positional draw order swapped | `init-matches-documented-draw-order` | survived the 24-case suite; killed by the review's added test | yes (test added) |
| M7 | not preserved | `init-partial-allocation-failure` | killed | n/a |
| M8 | not preserved | `init-rejects-invalid-input` | killed | n/a |
| M9 | `param_count` check moved after the loop that reads `blocks` | log ends mid-suite (stdout is buffered; the process crashed, no gate line) | survived the 24-case suite (the out-of-bounds read yields the same "reject"); now crashes in `ml_transformer_shapes_are_valid` (plan: confirmed with gdb) | yes (test added, Windows only, see section 6) |
| M10 | not preserved | `is-valid-rejects-every-corruption` | killed | n/a |
| M11 | not preserved | `is-valid-rejects-every-corruption` | killed | n/a |
| M12 | not preserved | `init-exact-shapes-all-groups` | killed | n/a |
| M13 | not preserved | `init-exact-shapes-all-groups` | killed | n/a |
| M14 | not preserved | `init-seed-changes-every-large-matrix` | killed | n/a |
| M15 | w_q / w_k fill order swapped | `init-matches-documented-draw-order` | survived the 24-case suite; killed by the review's added test | yes (test added) |
| M16 | not preserved | `init-exact-shapes-all-groups` | killed | n/a |
| M17 | not preserved | `init-is-deterministic` | killed | n/a |
| M18 | not preserved | `init-value-ranges` | killed | n/a |
| M19 | final element-count cross-check replaced by `return 1` | log: no failure | alive, equivalent (section 3) | not applicable |
| M20 | `>` versus `>=` in a static overflow helper (`checked_mul` or `checked_add`; which of M20/M21 is which was not preserved) | log: no failure | alive in the review; **killed in this closure** (section 5) | yes (test added in closure) |
| M21 | the other helper's `>` versus `>=` | log: no failure | alive in the review; **killed in this closure** (section 5) | yes (test added in closure) |
| M22 | not preserved | **no log saved** | unconfirmed by saved evidence | n/a |
| M23 | not preserved | `is-valid-rejects-every-corruption` | killed | n/a |
| M24 | not preserved | **no log saved** | unconfirmed by saved evidence | n/a |
| M25 | not preserved | `init-exact-shapes-all-groups` | killed | n/a |
| M26 | not preserved | `init-exact-shapes-all-groups` | killed | n/a |
| M27 | not preserved | `init-constant-groups` | killed | n/a |
| M28 | not preserved | **no log saved** | unconfirmed by saved evidence | n/a |
| M29 | not preserved | **no log saved** | unconfirmed by saved evidence | n/a |
| M30 | not preserved | **no log saved** | unconfirmed by saved evidence | n/a |
| M31 | Xavier bound 29% too small | `init-matches-documented-draw-order` | survived the 24-case suite (range and `0.5 x std` checks cannot see it); killed by the added test | yes (test added) |
| M32 | not preserved | `init-non-degenerate` | killed | n/a |

## 3. Equivalent mutant left alive: M19

M19 replaces the last line of `ml_transformer_is_valid`,
`return sum == model->param_count;`, with `return 1;`.

Reason no input can distinguish it: `sum` is accumulated from the per-buffer
element counts returned by `ml_transformer_buffer_at`, which computes each count
from the configuration alone (for example `checked_mul(d, d)` for `w_q`), never
from the stored `mat_t` rows and columns. Earlier in the same function
`ml_transformer_config_param_count` must equal `param_count`, and
`ml_transformer_shapes_are_valid` must pass. So `sum != param_count` at the final
line would need the closed formula and the buffer enumeration to disagree for a
valid configuration; that is a defect in the code, not a reachable model state.
Corrupting `param_count` or any configuration field is rejected earlier. The
line is a defence-in-depth cross-check; the suite checks the same agreement from
the formula side (`count-formula-sweep`, six hand-computed cases).

## 4. Mutant 3 correction

The review brief's mutant 3, "use `d_ff` instead of `d_model` for the row count
of `w_2`", is a **no-op as written**: `w_2` is already `d_ff x d_model`
(`ml_transformer.c`, `case 10: ... checked_mul(f, d, count)`), so the
replacement produces identical code. Its result is therefore not evidence of
anything. The review ran variants 3b and 3c instead; both were killed (table).
The saved logs record only which test killed each variant; the exact edits of
3b and 3c were not preserved, so this report cannot restate them.

## 5. M20 / M21: the plan's reason was wrong; they are now killed

The plan left M20/M21 alive with the reason "the exact boundary is unreachable
through the public API". That is incorrect. Both boundaries are reachable with
pure arithmetic through `ml_transformer_config_param_count` /
`ml_transformer_config_param_bytes`, which allocate nothing:

- `{d_model 2147450880, d_ff 65279, n_layers 1, max_seq_len 131069}` has
  `count == SIZE_MAX` exactly (64-bit), so the last `checked_add(total, 256)`
  must accept a sum equal to `SIZE_MAX`; `>=` rejects it.
- `{d_model 1000000000, d_ff 1, n_layers 1, max_seq_len 1}` has
  `count == 4000000522000000257`, inside `(SIZE_MAX/5, SIZE_MAX/4]`, so
  `checked_mul(count, 4)` is called with `4 == SIZE_MAX / count`, and the
  byte size (16000002088000001028) still fits; `>=` rejects it.

Evidence (scratch tree `C:\tepegoz-build\tr3-mut-src`, build
`C:\tepegoz-build\tr3-mut`; the review's own M20/M21 edits were not
preserved, so these are re-created equivalents: line 16
`b > SIZE_MAX / a` -> `>=`, and line 24 `b > SIZE_MAX - a` -> `>=`):

| Case | Suite | Result |
|---|---|---|
| mul `>=` mutant | 26 cases (before) | survived: exit 0, `TR3 FINAL RESULT: PASS` |
| add `>=` mutant | 26 cases (before) | survived: exit 0, `TR3 FINAL RESULT: PASS` |
| unmutated | 27 cases (with new test) | PASS |
| mul `>=` mutant | 27 cases | killed: `count-and-bytes-at-exact-size-boundaries` FAIL, exit 1, `TR3 FINAL RESULT: FAIL` |
| add `>=` mutant | 27 cases | killed: same test, exit 1, `TR3 FINAL RESULT: FAIL` |

Change: one test, `count-and-bytes-at-exact-size-boundaries`, added to
`engine/src/ml_transformer_test.c` (test-only; compiled to a stub unless
`SIZE_MAX == 0xFFFFFFFFFFFFFFFF`, like the existing 64-bit-only cases). No
production code changed.

## 6. UBSan

Flags (all targets, same warning flags as the normal build):
`-DCMAKE_C_FLAGS="-fsanitize=undefined -fsanitize-undefined-trap-on-error"`
and `-DCMAKE_EXE_LINKER_FLAGS` with the same two options; GCC 13.1.0,
Debug, build directories `C:\tepegoz-build\tr3-ubsan` (first run) and
`C:\tepegoz-build\tr3-ubsan2` (final run).

- The earlier claim ("clean for TR3 but needs one pre-existing signed overflow in
  `ml_timer_test.c` excluded") was **verified true**, and the overflow
  reproduced: the first UBSan run of `engine_smoke` died with SIGILL (exit 132)
  in the timer suite. Under CLion's gdb
  (`C:\tepegoz-build\tr3-ubsan.gdb.log`): `ml_timer_test_busy_work ()` at
  `engine/src/ml_timer_test.c:12`, `sink += i;`, called from
  `ml_run_timer_test` (line 71). The running sum of 0..199999 is about
  2.0e10, which exceeds `INT_MAX`: genuine signed-overflow undefined behaviour,
  in test code, not in production code and not in TR3.
- Fix (test-only, `ml_timer_test.c`): the accumulator is
  `volatile unsigned int` and the add is `(unsigned int)i`, with a comment
  naming the reproduction. The loop is still busy work. Because no production
  code changed, the UBSan run itself is the regression evidence: SIGILL before
  the fix, exit 0 after.
- After the fix, the whole suite was rebuilt and rerun from a new directory.
  `engine_smoke`: exit 0, 21/21 startup suites, `TR1` and `TR3 FINAL RESULT:
  PASS`, 27 `ml_transformer` cases PASS; `dataset_close_failure` and
  `review_regressions` exit 0; `engine_runner train --arch transformer` exit 1.
  No further trap occurred, so no other UB was found in what these programs
  executed.
- `runtime error` lines: **none** in the logs
  (`C:\tepegoz-build\tr3-ubsan.smoke2.log`, `...tr3-ubsan2.smoke.log`) and
  `grep -c "runtime error"` is 0. **This count is not evidence by itself**:
  trap mode aborts instead of printing a message, so no such line can ever
  appear. The evidence is the trap before the fix and the clean exit after.
  The diagnostic mode (`-fsanitize=undefined` without trap) cannot be linked on
  this toolchain (`ld: cannot find -lubsan`), so message-level output is not
  available here.
- UBSan covers only code paths the programs executed; it is not a proof of
  absence of undefined behaviour. AddressSanitizer is not available either
  (no runtime in the CLion MinGW toolchain).

## 7. Platform and toolchain residual risks

| Item | Status | Reason it stayed open |
|---|---|---|
| `is-valid-does-not-read-past-blocks-array` | runs on **Windows only**; every other platform compiles a stub that returns OK | the test uses a `PAGE_NOACCESS` guard page through the Windows API; no POSIX equivalent was written, and no non-Windows machine is available here. On other platforms the M9 ordering defect is not covered by any test. |
| MSVC (`/W4 /WX`) | **not run** | Visual Studio 18 BuildTools exists (`...\BuildTools\VC\Tools\MSVC\14.51.36231`, `vcvarsall.bat x86_amd64` initializes, `cl.exe` host x86 target x64) but a probe `#include <stdio.h>` failed with `C1083`: there is no Windows SDK (`C:\Program Files (x86)\Windows Kits\10` contains only `Catalogs` and `Redist`, no `Include`/`Lib`). `where cl` finds nothing on PATH. Nothing was installed. |
| Linux / macOS, clang | **not run** | WSL is not installed (`wsl --status`); no other compiler on PATH |
| `size_t` narrower than 64 bits | not run | two overflow sub-cases and the new boundary test are compiled out |
| mutants M22, M24, M28, M29, M30 | unconfirmed by saved evidence | no logs saved (section 2) |
| mutation definitions for most mutants | not preserved | the original scripts were not kept; the table cannot show what they changed |
| AddressSanitizer | not run | no runtime in this toolchain |
| out-of-memory and multithreaded use | not exercised | allocator failure is injected by the suite; real exhaustion and threads were not tested |

## 8. What this closure run changed

- `engine/src/ml_timer_test.c` (test-only, UB fix, section 6)
- `engine/src/ml_transformer_test.c` (one new test case, section 5)
- `docs/TR3_REVIEW_REPORT.md` (this file)
- `docs/TR3_EXECUTION_PLAN.md`, `docs/ROADMAP.md`, `docs/ARCHITECTURE.md`
  (wording only; see the final report of the run)

No production source, MLP code, `TEZ1` code, CLI default or existing test
expectation changed. At this historical closure run, TR3 Approval and Release
were not set. The expanded TR3 was later approved as recorded in the roadmap;
Release remains unset.
