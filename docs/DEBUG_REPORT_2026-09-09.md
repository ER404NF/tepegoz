# Training review fixes — 2026-09-09

Resolved all three findings from the training-path review.

## Changes

1. **Checkpoint reporting:** Failed scheduled writes warn on stderr and
   increment `checkpoint_save_failures`; successful writes increment
   `checkpoint_saves`. Counts reset on each validated run. Training continues
   and the library's return status still describes training itself. The runner
   prints a separate checkpoint summary and exits 1 if any scheduled save
   failed. Successful saves exit 0. A run that never reaches its save cadence
   reports `NOT SAVED`; no new final-save policy was introduced.
2. **Loss-output overlap:** Training and evaluation reject output overlap with
   the configuration, context object, dataset, model parameters, or Adam
   buffers. Configuration overlap with context-owned storage is also rejected.
   Checks occur before sampling, parameter updates, or reporting-counter reset.
3. **Optimizer precision:** Shared validation checks active optimizer settings
   in their float execution precision. Out-of-range values are rejected before
   casting; positive values that become zero and betas that become one are
   rejected too. CLI parsing, training setup, and the training loop enforce
   this before expensive work. Unused Adam settings remain irrelevant to SGD
   at the API boundary. Inference temperature retains its double-precision
   validation and is not constrained to the optimizer's float range.

## Evidence

- New CLI regression failed before implementation:
  `cmake-build-debug/debug-training-cli-red.log`.
- New loss-output regression failed before overlap guards:
  `cmake-build-debug/debug-training-overlap-red.log`.
- Strict C11 rebuild of both executables passed.
- Final suite: **20/20 test groups**, MS1–MS7 and TR1 PASS:
  `cmake-build-debug/debug-training-final.log`.
- Tests exercise training and evaluation overlap in six storage categories,
  six direct-API numeric failures before RNG/state mutation or dataset I/O,
  three failed saves without aborting Adam updates, and a subsequent successful
  run that resets the reporting counters.
- CLI: failing checkpoint path produced a warning, `train summary: PASS`,
  `checkpoint summary: FAIL`, and exit 1. A successful save produced both PASS
  summaries and exit 0. `--lr 1e300` was rejected during parsing, without
  dataset loading. Evidence: `debug-training-cli-failure.log/.err`,
  `debug-training-cli-success.log`, `debug-training-cli-invalid.log` in the
  build directory. Runner smoke also passed.

Verification used the local Windows MinGW toolchain. Adding reporting fields
changes the layout of `ml_train_context`; callers embedding it must rebuild.
