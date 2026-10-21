# Debug report: review first batch

The supplied review says 16 findings but enumerates 17. This batch implements
its recommended first batch: 1, 5-10, 15, and 16. No external LLM dependency added.

## Changes

- **1:** Checkpoint probing now distinguishes ENOENT from other open errors.
  Other open errors and close errors return IO_ERROR with an empty training
  context instead of initializing fresh weights.
- **5:** CLI, training setup, and inference reject seeds outside 1..UINT32_MAX.
  Seed storage remains unsigned long long for source compatibility.
- **6-7:** Inference rejects training-only CLI flags, including --ctx. Help and
  resolved inference configuration identify checkpoint-owned context length.
- **8:** CLI and generation API reject top-k greater than 256; 0 and 256 remain
  supported unrestricted values.
- **9:** New ml_generate_bytes API accepts an explicit binary prompt length.
  The existing text API delegates to it; command-line prompts remain text.
- **10:** Evaluation failure emits a warning containing step and status. It
  remains nonfatal, as specified by the existing training API contract.
- **15:** CTest registers engine_smoke with the build directory as working directory.
- **16:** Toolchain bootstrap is labeled as build/execution evidence, rather
  than an unconditional test PASS. Milestone aggregate logic is unchanged.

## Verification

- Strict Windows MinGW C11 build of engine_smoke and engine_runner passed.
- CTest discovered and passed engine_smoke: 20/20 grouped tests, MS1-MS7 and TR1 PASS.
- New regressions cover a Windows checkpoint locked against sharing, API/CLI
  oversized seeds, ignored inference flags, top-k boundaries, and embedded-zero
  prompts with a known-answer model whose output depends on the zero bytes.
- CLI probe with 9 training bytes and 1 validation byte produced the evaluation
  warning at step 1 while training completed successfully.
- An inference invocation supplying --ctx was rejected during parsing.
- Evidence: cmake-build-debug/Testing/Temporary/LastTest.log,
  cmake-build-debug/debug-review-eval.log, and debug-review-invalid-cli.log.
- POSIX checkpoint permission behavior was not runtime-tested. No allocator
  failure injection or power-loss experiment was performed.

## Remaining review scope

- **2-4:** Full training-state resume (Adam moments/step, RNG positions, global
  progress) remains a coordinated checkpoint-format milestone. Current saves
  remain model-only warm starts, not exact trajectory continuation.
- **11-13:** Pre-allocation checkpoint-size validation, payload integrity, and
  power-loss durability remain open for the persistence follow-up.
- **14:** Escaping generated terminal control bytes remains open.
- **17:** Dataset close-error reporting remains open.

No claim is made that all 17 findings are resolved by this batch.

## Second batch: remaining original findings

Implemented 2-4 and 11-14/17: full-state atomic checkpoints and global cadence,
pre-allocation size checks with a 256 MiB file limit, CRC-32 integrity, OS file
flush/directory synchronization, escaped terminal bytes, and dataset close-error
reporting. The remaining-scope list above records the earlier batch boundary;
it is superseded by this section.

Verified: strict Windows build; 20/20 smoke groups including exact-byte final
checkpoint equivalence for uninterrupted vs resumed SGD and Adam; rejection of
changed dataset/settings, finite-float bit corruption, and huge header dimensions;
inference consumption of full-state and legacy model-only files; terminal ESC
escaping. POSIX durability code is source-reviewed only; no physical power-loss
test was performed. Legacy v1 files necessarily retain their original absence
of checksums and training state. Rebuild callers for the new context layout.
