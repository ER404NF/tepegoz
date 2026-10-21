# Debug report — 2026-09-06

## Continuation: inference temperature range

Reproduced and fixed temperature arithmetic in `ml_generate`. Previously,
casting `1/temp` to float overflowed for tiny positive finite temperatures,
and rounded to zero for huge ones. The latter also erased logit ordering
before top-k, allowing `topk=1` to sample outside the unique maximum.
Scaling large finite logits before centering could fail even at temp 0.5.

Generation now filters the original logits first, subtracts each row maximum,
and divides by temperature in double precision. Values below float range
become negative infinity (zero probability), while a retained maximum stays
zero. Added regression cases for extreme temperatures, cold sampling without
top-k, and identical seeded uniform output with zero versus `FLT_MAX` logits.

- New regression failed before the implementation fix:
  `cmake-build-debug/debug-temperature-red.log`.
- Strict rebuild passed; **20/20 test groups passed**, MS1–MS7 and TR1 PASS:
  `cmake-build-debug/debug-temperature-green.log`.
- Actual runner training/checkpoint creation and inference at temperatures
  `1e-300` and `1e300`, both with top-k 1, exited 0:
  `cmake-build-debug/debug-temperature-cli/*.log`.
- Updated the inference API and architecture descriptions. Centering changes
  float rounding, so historical output sequences may differ even though each
  fixed-seed run remains deterministic.

## Initial pass

Scope: strict build, execution of the current test suite, and diagnosis of
the failures it exposed. This is not an exhaustive audit of every engine API.

## Findings and fixes

1. **Build blocker in `top_matrix_test.c`.** The Frobenius-norm test called
   `top_matrix_zero_row`, which is neither declared nor implemented. Replaced
   it with two calls to the existing element setter. The strict compiler
   reproduced the implicit-declaration error before the fix.
2. **Incorrect overflow fixture in `top_tensor_test.c`.** Adding 2 to
   `FLT_MAX` rounds back to `FLT_MAX`, including in the double intermediate.
   The test incorrectly expected rejection. The last destination cell now
   starts at `FLT_MAX`, so adding the bias really exceeds the float range.
   The test still verifies that rejection leaves the output unchanged.
3. **Incorrect MCC matrix dimensions in `top_matrix_test.c`.** A 2x2
   fixture was reused for subsequent three-class cases, including class 2.
   Recreate a 3x3 matrix before those cases. The bounds checks remain intact.
4. **Incorrect weighted-Jaccard fixture.** Its class score was already
   infinite (2 / 1e-308), although the test intended finite class scores
   with an overflowing weighted product. Use epsilon 2e-308 and expected
   weighted result +/-5e307. This retains the intended product-overflow test.
5. **Jaccard normalization underflow in `top_matrix.c`.** With finite signed
   entries, normalization could erase the only nonzero union contribution
   after larger entries cancelled. For example, class 0 in
   `[[2,2,0],[-4,0,0],[tiny,0,0]]`, where `tiny=nextafter(0,1)`, returned
   zero instead of positive infinity. Retain entries that normalize to zero,
   including TP, and use their unscaled residual if the scaled union cancels.
   Added direct tests for positive/negative infinity, a true zero union, and
   the finite result `tiny/(2*tiny)=0.5`. The last case failed before the TP
   residual fix and passes afterward. Updated the API contract comment.

## Validation

- CLion bundled MinGW/GCC and CMake; C11 with
  `-Wall -Wextra -Wpedantic -Werror`.
- Rebuilt both `engine_smoke` and `engine_runner` successfully.
- `engine_smoke`: **20 test groups passed, 0 failed**; MS1–MS7 and TR1 gates
  report PASS. These are grouped suites, not a count of individual assertions.
- `engine_runner smoke`: PASS, exit 0.
- Logs: `cmake-build-debug/debug-final.log` and
  `cmake-build-debug/debug-runner.log`. Intermediate reproduction logs are
  in the same build directory (`debug-after-fixtures.log`,
  `debug-regression-red.log`).

The first shell build lacked the MinGW bin directory in PATH. Adding it to
the process PATH exposed the actual source error. Existing executable output
from before the successful rebuild was not used as acceptance evidence.

Reproduction commands from the ML directory in PowerShell:

```powershell
$env:PATH = 'C:\Program Files\JetBrains\CLion 2024.3.3\bin\mingw\bin;' + $env:PATH
& 'C:\Program Files\JetBrains\CLion 2024.3.3\bin\cmake\win\x64\bin\cmake.exe' --build cmake-build-debug --target engine_smoke engine_runner
# Continue only if the build exits 0.
Push-Location cmake-build-debug
./engine_smoke.exe
./engine_runner.exe smoke
Pop-Location
```
