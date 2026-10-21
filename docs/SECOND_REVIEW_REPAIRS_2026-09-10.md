# Second review repairs

The supplied second review announces 14 issues but enumerates 16. All numbered
items are addressed below. This work follows the remaining original-review
checkpoint and I/O repairs described in DEBUG_REPORT_2026-09-10.md.

| Findings | Resolution |
| --- | --- |
| 1 | Per the user's explicit decision, preserve signed metrics and add `top_matrix_confusion_counts_are_valid` for finite, square, nonnegative counts. No global rejection of signed inputs. |
| 2-3 | Vector/matrix copy uses memmove for shifted overlap. |
| 4-5 | Arithmetic rejects shifted overlap; exact aliases remain supported. |
| 6 | Distinct owner swaps reject shared/overlapping buffers and metadata overlap. |
| 7-9 | Ordering and sorting reject nonfinite input, including singleton NaN vectors. |
| 10 | Lift evaluates TP*total/(row*column) with mantissa/exponent separation. Tiny prevalence can now yield the correct finite or overflowing lift. |
| 11 | Shared heapsort replaces both quadratic selection sorts: O(n log n), in place. |
| 12 | Duplicate detection sorts a scratch copy: O(n log n), O(n) storage; failures do not falsely report uniqueness. |
| 13 | Weighted detection rate, detection prevalence, and prevalence cache the total and calculate marginals in O(C^2) overall, retaining compensated accumulation. |
| 14-15 | Reusable attention workspace APIs allocate nothing per compute call, support cached forward probabilities, and eliminate materialized transposes. Convenience wrappers remain available. |
| 16 | LayerNorm stages outputs and computes once, preserving atomic output on numeric failure. |

## Verification

- Strict MinGW C11 builds with warnings treated as errors.
- engine_smoke: 20/20 groups, including existing signed extreme-value metrics,
  LayerNorm/attention known answers and numerical-gradient checks.
- dataset_close_failure: injected fclose error returns IO_ERROR and frees data.
- review_regressions: overlap copies/arithmetic/swaps; singleton and multi-value
  NaN handling; sorting/duplicate checks on 20,000 values; count validation;
  finite/overflowing extreme lift; signed and nonnegative weighted metrics;
  repeated attention workspace use and cached/recomputed gradient equivalence.
- Full training resume tests compare final checkpoints byte for byte for both
  SGD and Adam and reject changed settings/data.
- Terminal ESC and legacy-v1 loading probes passed (debug-terminal-escaped.log).

CTest evidence: cmake-build-debug/Testing/Temporary/LastTest.log.

## Boundaries

No transformer model implementation or external ML/runtime dependency was added.
Attention cache reuse requires unchanged Q/K data and a successful preceding
forward on that workspace. Allocation-owning convenience APIs still allocate;
model code should use the workspace APIs for repeated calls. LayerNorm now uses
output scratch storage, an intentional memory-for-compute tradeoff. Complexity
claims follow the algorithms; no hardware performance benchmark is claimed.
POSIX synchronization code has not been runtime-tested here and no physical
power-loss test was performed. Legacy v1 checkpoints cannot acquire missing
integrity or training-state information retroactively.
