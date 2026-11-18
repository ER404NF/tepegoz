# TR11 Independent Review Closure - 2026-11-16

## Status

TR11 independent-review Implementation and Verification are COMPLETE. The
owner approved TR11 on 2026-11-18; Release remains UNSET. SCALE-0 and SC1-SC4
are not approved.

## Findings and repairs

1. Manifest validation and canonicalization used nested pairwise/selection
   loops. A shared checked index now validates each record once and performs
   deterministic bottom-up merge sorts by source and exact-content identity.
   Audit, decode, serialization, and identity are O(n log n), down from O(n^2),
   while preserving source order, exact SHA-256 plus byte-count semantics,
   cross-split pair counts, and transactional outputs.
2. POSIX save could return failure after `rename()` had already published the
   replacement. Atomic replacement is now the commit point. Pre-commit failure
   preserves the old file; post-commit directory sync/close uncertainty returns
   publication success and never claims rollback. Physical power-loss
   durability remains uncertified.
3. The aggregate gate and its CLI workflow used command strings and `system()`.
   A shared direct-process helper now uses `CreateProcess` on Windows and
   `fork`/`execv`/`waitpid` on POSIX, preserving argv exactly and propagating
   startup failure, nonzero exit, and abnormal termination.

The broader review also found that manifest load APIs rewrote decoder
allocation failure as corrupt-state failure. They now preserve
`ML_STATUS_ERROR` without publishing caller outputs.

## Tests added or strengthened

- Audit at the exact 193,397-record supported limit with a deterministic
  `2*n*ceil(log2(n))` upper bound across both indexed sorts.
- Exact/source duplicates at opposite ends, cross-split accounting, indexed
  allocation failures, and audit/load output preservation.
- All seven manifest-save allocation sites; pre-commit open/write/flush/file
  sync/close/replace/cleanup faults; post-replace, directory-sync, and
  directory-close publication semantics; no temporary-file leaks.
- Direct child paths and arguments containing spaces and shell metacharacters,
  plus nonzero exit, signal termination, and startup failure. Negative cases
  prohibit `TR11 FINAL RESULT: PASS`.

## Local verification

Using bundled CLion 2024.3.3 CMake, Ninja, and MinGW GCC 13.1.0 with repository
warnings-as-errors unchanged:

- Fresh Debug build and complete CTest: 19/19 PASS.
- Fresh Release build and complete CTest: 19/19 PASS.
- Fresh Debug UBSan trap-mode build and complete CTest: 19/19 PASS.
- Focused manifest and direct-process selection: 5/5 PASS.
- Verbose aggregate output contains the exact line
  `TR11 FINAL RESULT: PASS`.

Build directories were `cmake-build-tr11-review-debug`,
`cmake-build-tr11-review-release`, and `cmake-build-tr11-review-ubsan`; they are
ignored build products and are not committed.

## Hosted verification

- Repair commit: `8b9ef257bae02dfc5a5e6537d107ef4f900bd044`.
- GitHub Actions: <https://github.com/ER404NF/tepegoz/actions/runs/43926368493>.
- Result: 10/10 jobs PASS across Linux GCC/Clang Debug/Release, macOS Clang
  Debug/Release, Windows MSVC Debug/Release, Windows MinGW Debug/Release, and
  the hosted ASan+LSan+UBSan job.

The historical run 43680829237 is not used as evidence for these repairs.

## Owner approval

The owner approved the documented TR11 reference scope on 2026-11-18 based on:

- independent-review repair commit
  `8b9ef257bae02dfc5a5e6537d107ef4f900bd044`;
- current verified main commit
  `53b0cffef62c11ae757f5a6339e7f4ca73a0e876`; and
- GitHub Actions run
  <https://github.com/ER404NF/tepegoz/actions/runs/43927558610>, which passed
  all ten supported jobs.

Approval accepts the documented policy, adapter, sampler, tokenizer, and
durability limitations. It does not set Release and does not approve SCALE-0
or SC1-SC4.

## Remaining limitations

Policy v1 remains a deterministic reference filter rather than semantic
safety/privacy classification. The trainer adapter remains capped at 256 MiB,
and logical-shard sampling remains a correctness reference. No production
corpus, physical power-loss survival, accelerator execution, distributed
recovery, scale readiness, or Release is claimed.
