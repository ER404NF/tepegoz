# TR3 missing-work report

Date: 2026-10-21  
Scope: current TEPEGOZ source tree after the Transformer v1 vertical-slice implementation  
Decision: **TR3 is implemented and locally green, but remains `READY FOR REVIEW`;
Approval stays unset until hosted sanitizer/compiler evidence is green, and
Release remains a separate owner decision.**

## 0. Closure update (2026-10-21)

Both source-level blockers identified by this report are now closed: training
setup is transactional across repeated setup/failure/recovery, and TEZT v2 has
canonical serialization, CRC32C integrity, bounded decoding, deliberate v1
rejection, durable temporary-file synchronization and transactional load/save
tests. Focused Transformer tests are independently registered with CTest, and
inference reuses its full-window workspace while preserving outputs on failure.

Approval and Release remain unset. The bundled Windows MinGW toolchain cannot
link ASan because `libasan` is absent. A hosted ASan/LSan/UBSan job and the
Linux GCC/Clang, macOS Clang, Windows MSVC and Windows MinGW Debug/Release
matrix are configured in `.github/workflows/ci.yml`; no result from those
external jobs is claimed in this local report. Physical power-loss behavior is
also not claimed beyond the implemented sync/atomic-replacement contract.

## 1. Evidence refreshed for this report

- Fresh CLion GCC/Ninja Debug and Release builds completed: 52/52 steps each.
- `engine_smoke` completed with 28/28 startup suites passing, including MS1-MS7, TR1, TR3-A, and the aggregate TR3 suites.
- Fresh CTest reruns completed: 8/8 tests passed in both Debug and Release,
  including the five independently selectable Transformer entries.
- Reproduction used CLion's bundled CTest because `ctest.exe` is not on the default PowerShell `PATH`:

  ```powershell
  & 'C:\Program Files\JetBrains\CLion 2024.3.3\bin\cmake\win\x64\bin\ctest.exe' `
    --test-dir 'C:\tepegoz-build\missing-report-20261021' --output-on-failure
  ```

This proves the current Windows/CLion configuration is green. It does not supply the missing platform, sanitizer, persistence, or product-scale evidence listed below.

## 2. Original approval blockers (closed in source)

### B1. TEZT had no payload-integrity check - CLOSED

**Priority score: 30** — Impact 5, Risk 5, Effort 3.

The original implementation serialized a magic value, version, metadata, model
parameters, and optimizer state without a checksum. TEZT v2 now closes this gap
as described in the closure update and evidence packet.

The current negative test covers only a four-byte invalid file and a valid file with a trailing byte. Therefore the previous broad phrase "corruption rejection" is stronger than the automated evidence.

Required closure:

1. Define TEZT v2 with a canonical payload length and checksum (at minimum CRC32C; prefer a cryptographic digest if checkpoints may cross a trust boundary).
2. Verify the checksum before committing loaded state.
3. Keep v1 compatibility only through an explicit policy; never silently treat an unverified v1 file as equally trustworthy.
4. Add tests for truncated headers/payloads, corrupt dimensions and version, NaN/Inf values, finite parameter and Adam-state bit flips, checksum mismatch, extra bytes, and transactional preservation of the destination on every rejection.

### B2. Training setup could leak an already-owned context - CLOSED

**Priority score: 32** — Impact 4, Risk 4, Effort 2.

The original `ml_transformer_train_setup()` immediately zeroed the supplied
context, losing owned pointers on repeated setup. It now builds a complete
replacement and commits only after success.

Required closure:

1. Choose and document one lifecycle contract: either setup accepts only a provably empty context and rejects other states, or it builds a temporary context transactionally and replaces/frees the old context only after success.
2. Apply equally explicit ownership and failure-preservation contracts to checkpoint model loading and inference output parameters.
3. Add repeated-setup, setup-after-failure, load-into-existing-model, and failure-preserves-old-state tests under leak detection.

## 3. Required hardening before Release

These do not invalidate the local v1 functional result, but they remain missing release evidence or engineering work.

| Rank | Missing work | Score | Why it matters | Closure evidence |
|---:|---|---:|---|---|
| 1 | ASan or equivalent leak/heap run | 28 | UBSan does not detect leaks, use-after-free, or many heap violations; this is especially important for B2. | Clean complete runtime suite under ASan/LSan or the platform equivalent. |
| 2 | Cross-platform/compiler matrix | 21 | Only the current Windows CLion GCC path is proven. MSVC, Linux, macOS, compiler warnings, and platform-specific checkpoint replacement remain unverified. | Clean Debug/Release builds and full tests on every supported compiler/OS. |
| 3 | Checkpoint failure-injection suite - locally closed | 32 | Write, flush, close, replace, short-read, and corrupt-state failures are now deterministic test seams. | Tests prove prior-destination preservation and no owned temporary files. |
| 4 | Power-loss durability - software contract closed, hardware pending | 16 | File and directory synchronization are explicit; physical device/filesystem power-loss behavior remains external evidence. | Software fault paths pass; no physical certification is claimed. |
| 5 | Portable TEZT encoding - closed | 12 | TEZT v2 is fixed-width canonical little-endian with documented IEEE-754 encodings. | Byte-order fixtures and roundtrip/corruption tests pass locally. |
| 6 | Resource limits for untrusted checkpoints - closed | 14 | Product limits are checked before model/optimizer allocation. | Oversized and malicious valid-checksum dimensions are rejected. |
| 7 | Isolated test registration - closed | 20 | Transformer groups have dedicated CTest entries and labels. | Training, roundtrip, corruption, resume, inference and aggregate selection pass. |
| 8 | Roadmap gate-name cleanup - closed | 20 | Historical aggregate-flow names now use TR3-A through TR3-I. | No obsolete numbered final-result label remains in the flow. |

Score formula: `(Impact + Risk) x (6 - Effort)`, with each input rated 1-5. Higher is more urgent; the score orders work but does not replace dependency order.

## 4. Product and scale work still deliberately deferred

The following are not secretly included in the current TR3 result. They are explicitly deferred in the roadmap and therefore remain missing from a complete production language-model system:

- TR10: multi-layer/multi-head capability beyond the currently accepted v1 constraints.
- TR11: advanced tokenizer and production data pipeline.
- SCALE-0: explicit accelerator/distributed architecture decision.
- SC1: accelerator backend.
- SC2: distributed training and recovery.
- SC3: large-scale pretraining and data governance.
- SC4: post-training, broader evaluation, and safety.
- Efficient autoregressive inference: generation now reuses its workspace once
  the retained context length is stable, but it still recomputes the full
  retained context for every token. KV caching is assigned to TR10 after the
  multi-head cache layout and invalidation contract are fixed.
- Broader quality evidence: the current structured-corpus loss reduction and deterministic generation tests prove mechanics, not useful language quality, generalization, safety, or production readiness.

If "TR3 fully done" means the roadmap-defined **Transformer v1 vertical slice**, close B1 and B2, run the release-hardening gates, then obtain owner approval. If it means **nothing in the overall Transformer program remains**, TR10, TR11, SCALE-0, and SC1-SC4 must also be planned and completed; changing their status is a separate scope decision and must not be hidden inside TR3 approval.

## 5. Recommended execution order

1. Fix B2's context lifecycle contract and add leak/failure-preservation tests.
2. Introduce TEZT v2 integrity protection and the full corruption matrix for B1.
3. Run the complete suite under ASan/LSan and UBSan.
4. Add checkpoint I/O failure injection and certify the chosen durability contract.
5. Make TEZT portable or explicitly restrict/support its platform contract.
6. Run the supported compiler/OS matrix.
7. Clean up roadmap gate names and split the coarse CTest registration.
8. Re-run fresh Debug and Release builds, 28/28 runtime suites, and all CTest entries.
9. Present the resulting evidence for owner Approval; set Release only through the separate release gate.
10. After approval, execute the explicitly deferred roadmap in dependency order rather than treating it as already covered by TR3.

## 6. Approval checklist

Do not mark TR3 `APPROVED` until all boxes below are evidenced:

- [x] B1 payload integrity and full corruption tests are complete.
- [ ] B2 lifecycle ownership is fixed/documented and behavior-tested; the
  ASan/LSan leak run remains pending in hosted CI.
- [x] Full local MinGW Debug and Release builds are warning-clean.
- [x] Complete local runtime and CTest suites pass after the fixes.
- [ ] ASan/LSan or equivalent memory-safety run passes.
- [ ] Supported platform/compiler matrix passes, or the support contract is explicitly narrowed.
- [x] Checkpoint portability and software durability contracts are explicit
  and tested to the promised level; physical power-loss certification is
  explicitly excluded.
- [x] Roadmap and execution-plan terminology identify exactly what Approval includes and excludes.
- [ ] Owner performs the explicit approval action; Release remains a separate decision.

