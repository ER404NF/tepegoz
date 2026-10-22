# TR3 approval evidence packet - 2026-10-21

Status: `PASS`. Approval is `APPROVED`; Release is `UNSET`.

Owner approval recorded: 2026-10-22. Approval accepts the documented
CPU/reference scope and excludes physical power-loss certification. It does not
approve Release, TR10, TR11, SCALE-0 or SC1-SC4.

Approval basis: commit `e82c2ccf1e907594a6e9541375aeddd4db268ac9` and
GitHub Actions run
<https://github.com/ER404NF/tepegoz/actions/runs/39798450271>.

## Implemented closure

- Training setup uses build-then-commit replacement. Repeated setup, failed
  replacement preservation, and recovery through a later valid setup are
  runtime-tested. Model-only checkpoint load likewise accepts only exact-empty
  or valid owned destinations and preserves them on failure.
- TEZT v2 uses canonical little-endian fixed-width fields, documented IEEE-754
  binary32/binary64 encodings, an exact payload length and CRC32C over all
  metadata/model/optimizer bytes. Native-layout, unauthenticated v1 is rejected.
- Decoder limits are enforced before model/optimizer allocation: 256 MiB file,
  20,000,000 parameters, d_model 4096, d_ff 16384, 256 layers and sequence
  length 65536.
- Corruption coverage includes version, dimensions, metadata/model/optimizer
  bit flips, valid-checksum NaN and Inf, truncated envelope and payload, extra
  bytes, oversized declarations and transactional destination preservation.
- Deterministic failure seams cover allocation, short read, write, flush, file
  sync, close and replace. Failed pre-replacement saves preserve the prior
  checkpoint and leave no owned temporary file.
- Inference stages output/count/statistics until success and reuses its
  workspace at stable context length. The allocation-count regression records
  one initialization and eleven reuses for twelve full-window tokens.
- CTest exposes independent training, checkpoint roundtrip, corruption,
  deterministic resume and inference entries plus the aggregate TR3 gate.
- Roadmap vocabulary is consistently TR3-A through TR3-I. KV caching is
  explicitly assigned to TR10 after multi-head cache shape/invalidation is
  defined; TR3 continues to use full-context recomputation.

## Fresh local evidence

Toolchain: CLion 2024.3.3 bundled CMake/Ninja and MinGW GCC 13.1.0 on Windows.

- Fresh Debug configure/build: 52/52 steps, exit 0, zero warnings.
- Fresh Release configure/build: 52/52 steps, exit 0, zero warnings.
- Debug `engine_smoke`: 28/28 startup groups, `TR3 FINAL RESULT: PASS`.
- Release `engine_smoke`: 28/28 startup groups, `TR3 FINAL RESULT: PASS`.
- Debug CTest: 8/8 pass.
- Release CTest: 8/8 pass.
- Release CLI transformer train/save: exit 0, checkpoint summary 2 saved/0
  failed, reached global step 4.
- Release CLI exact resume: exit 0, resumed through global step 6, checkpoint
  summary 1 saved/0 failed.
- Release CLI inference: exit 0, inference summary PASS.

Build trees:

- `C:\tepegoz-build\missing-work-20261021-final-debug`
- `C:\tepegoz-build\missing-work-20261021-final-release`

## Hosted CI evidence

GitHub Actions run:
<https://github.com/ER404NF/tepegoz/actions/runs/39798450271>

- Overall conclusion: PASS.
- Linux GCC Debug and Release: PASS.
- Linux Clang Debug and Release: PASS.
- macOS Clang Debug and Release: PASS.
- Windows MSVC Debug and Release: PASS.
- Windows MinGW Debug and Release: PASS.
- Linux Clang ASan+LSan+UBSan complete CTest run: PASS.
- The checkout is clean and local `main` matches `origin/main` at the evidenced
  commit.

## Gates not claimed

- Local ASan/LSan: not available. The bundled MinGW linker reports
  `cannot find -lasan` during compiler validation. This local-toolchain limit
  is covered by the passing hosted Linux Clang ASan+LSan+UBSan job above.
- Physical power-loss durability: not certified. The implementation proves and
  tests the software contract (flush, file sync, close, atomic replacement and
  POSIX directory sync) but does not substitute for filesystem/device fault
  testing.
- Owner Approval: performed on 2026-10-22 for the documented CPU/reference
  scope, with the exclusions recorded above.
- Release: not performed; it remains a separate owner-controlled gate.

Immediate next action: retain Release as unset and begin no deferred milestone
without its separate authorization and dependency gate. Physical power-loss
certification, TR10, TR11, SCALE-0 and SC1-SC4 remain unapproved.
