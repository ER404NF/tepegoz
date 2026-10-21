# Jaccard cancellation regression — 2026-09-07

## Follow-up: three review findings resolved

This section supersedes the earlier FMA fallback described below.

1. **Jaccard subnormal ratio:** Reproduced `t/(4*t)` returning zero rather
   than 0.25. Replaced scaled normalization and its residual fallback with
   exact signed integer union accumulation, then mantissa/exponent division
   using the original numerator. Added 1,458 signed subnormal ratio cases
   across moderate and huge cancelling operands. This handles true zero,
   positive/negative unions, and finite ratios together.
2. **Inference output overlap:** Reproduced output/count overlap returning
   success with corrupted output. `ml_generate` now rejects overlap between
   the written output range, count storage, and configuration before loading
   a checkpoint or changing caller data. Tests cover partial output overlap,
   output/config overlap, count/config overlap, and unchanged rejected inputs.
3. **Checkpoint staging collisions:** Reproduced destruction of a preexisting
   staging file. Saves now use exclusive creation (`CREATE_NEW` on Windows,
   C11 `wbx` elsewhere), trying up to 128 candidate names in the destination
   directory. Each call cleans up only its own file. Four concurrent Windows
   writers exposed transient replacement error 5; bounded sharing/access
   retries resolved it. Persistent failures still return an I/O error.

Validation:

- Strict C11 rebuild of both executables: PASS.
- Full suite: **20/20 groups**, MS1–MS7 and TR1 PASS; runner smoke PASS.
- Windows concurrency regression: four writers, 32 saves each; all 128 saves
  succeeded, and the final checkpoint matched exactly one whole source model.
- Existing `.tmp` and `.tmp.0` sentinel files remain intact; no generated
  staging files remained after the final suite.
- Development-only Python/ctypes oracle checked 10,000 compiled-C Jaccard
  results against exact rational arithmetic within four ULPs. The engine
  remains C11 and has no Python runtime dependency. This helper lives only
  in `cmake-build-debug/debug_jaccard_oracle.py`.
- Red logs: `debug-jaccard-ratio-red.log`, `debug-infer-overlap-red.log`,
  `debug-checkpoint-red.log`. Final logs: `debug-three-fixes-final.log`,
  `debug-three-fixes-runner.log`, `debug-jaccard-oracle.log`, all under
  `cmake-build-debug`.

The POSIX exclusive-create branch was not executed on this Windows host.
Concurrent writers are last-successful-replacement-wins, not merged updates.
The exact union does not imply correctly rounded division for every input.

## Earlier cancellation fix (superseded)

Resolved the P2 finding from the review of the September 6 changes.

## Reproduction

Let `t = nextafter(0,1)`. For class 0 of
`[[2,2,t,3t],[-4,0,0,0],[-4t,0,0,0],[0,0,0,0]]`, the union is exactly zero.
The API defines the corresponding Jaccard score as zero, but the previous
fallback returned positive infinity. The new regression test reproduced
this failure before changing the implementation.

## Cause and fix

The fallback retained only entries whose normalized values became zero.
It missed rounding residuals from nonzero subnormal values, so their exact
cancellation was lost. The function now computes each normalization
residual with `fma(-normalized, scale, original)` and combines the residuals
with compensated summation. This includes TP once, and applies the residual
fallback when the scaled union cancels. Updated the API description.

Tests include the exact zero case and neighboring unions of positive and
negative `t`, which must produce positive and negative infinity respectively.
Existing tests still cover a finite subnormal ratio, huge counts, signed
cancellation, zero denominators, and weighted-Jaccard propagation.

## Verification

- Strict C11 MinGW build of `engine_smoke` and `engine_runner`: PASS.
- `engine_smoke`: 20 test groups passed, 0 failed; MS1–MS7 and TR1 PASS.
- Before-fix evidence: `cmake-build-debug/debug-cancellation-red.log`.
- After-fix evidence: `cmake-build-debug/debug-cancellation-green.log`.

This verifies the reported regression and its neighboring cases on the local
Windows toolchain; it is not a proof of exact summation for arbitrary inputs.
