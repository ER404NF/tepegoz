# SCALE-0 Execution Plan

## Status and boundary

SCALE-0 evidence gathering is complete and the owner approved the bounded
CUDA-first architecture on 2026-11-18. SCALE-0 Release remains unset. SC1
single-device engineering is authorized on the existing RTX 4060 Laptop GPU
at USD 0 additional spend. Toolkit installation, hardware procurement, cloud
spend, distributed execution, production data, pilot training and pretraining
remain unauthorized.

The CPU reference remains C11, deterministic where already promised, and the
numerical oracle for every future backend. An approved accelerator may be an
optional separately compiled library behind a C ABI; changing the repository's
C11-only build constraint requires an explicit owner decision.

## Completed evidence work

1. Added checked training/inference memory accounting for parameter, gradient,
   optimizer, workspace, attention, KV-cache, dataset, manifest, and checkpoint
   payloads. FP32 values describe the current reference allocations; FP16 and
   BF16 rows are architecture estimates with FP32 gradients, accumulation,
   Adam moments, dlogits, and current TEZT checkpoint encoding.
2. Exposed the cache arena query used by actual KV-cache initialization, so the
   accounting path and runtime allocation share one authoritative formula.
3. Added a Release profiler with setup separated from steady state, two warm-up
   passes, nine measured passes, median/p10/p90 reporting, output consumption,
   compiler/CPU/thread/build/commit identity, and peak-RSS observation.
4. Profiled three controlled CPU shapes and direct data, manifest, shard,
   checkpoint, forward, backward, optimizer, and autoregressive paths.
5. Compared four accelerator approaches plus the CPU oracle, classified current
   C11 components for retention, and prepared bounded experiment envelopes.
6. Prepared the exact owner decisions required before SC1 may begin.

## Reproduction

The local evidence used CLion 2024.3.3's bundled CMake/Ninja and MinGW GCC
13.1.0. Replace paths as needed for another supported toolchain.

```powershell
cmake -S . -B cmake-build-scale0-release-fresh -G Ninja `
  -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-scale0-release-fresh --target `
  scale_profiler scale_memory_report scale_accounting_tests -j 2
cmake-build-scale0-release-fresh\scale_profiler.exe
cmake-build-scale0-release-fresh\scale_memory_report.exe
ctest --test-dir cmake-build-scale0-release-fresh `
  -R '^scale_(accounting_tests|profiler_quick|memory_report)$' `
  --output-on-failure
```

`scale_profiler --quick` is the bounded CI/CTest smoke. The no-argument form is
the evidence run. Benchmark fixture files are created in the build working
directory and removed before exit.

## Verification completed

- Fresh strict-warning Debug: 22/22 CTests passed.
- Fresh strict-warning Release: 22/22 CTests passed.
- Fresh MinGW UBSan trap-mode Debug: 22/22 CTests passed.
- Focused accounting/profiler/report tests passed.
- The full Release profiler and memory report printed PASS.

Hosted matrix evidence is required on the final decision-package commit before
this package is presented as current. A green matrix validates portability of
the CPU evidence tools; it is not accelerator evidence.

## Authorized SC1 sequence

SC1 proceeds in this order under the recorded owner limits:

1. Define a backend-neutral C ABI for device discovery, buffers, streams,
   status mapping, and explicit synchronization. Preserve CPU objects and
   checkpoint semantics above the boundary.
2. Add one optional CUDA translation unit/library without changing the C11 CPU
   reference. First support FP32 allocation/copy and GEMM through cuBLASLt.
3. Add CPU-versus-device known-answer tests for matmul, embeddings, layer norm,
   attention, forward, backward, and optimizer updates.
4. Add BF16 with FP32 accumulation and master/optimizer state only after the
   FP32 path passes. FP16 is fallback, not the default recommendation.
5. Establish a library-kernel baseline. Add custom fused kernels only when a
   profile identifies a material bottleneck and a conformance test exists.
6. Complete single-device training, checkpoint roundtrip/resume, inference,
   leak/fault tests, and a 24-hour soak before any distributed work.
7. Begin NCCL and sharded-state design only as a separate SC2 step after SC1
   approval and Linux multi-GPU hardware evidence.

If the owner selects another option, the same CPU oracle and conformance order
apply, but vendor APIs, mixed-precision capabilities, and collective libraries
must be substituted explicitly in an accepted ADR revision.

## Stop condition

SCALE-0 is approved and SC1 may proceed. Stop any branch that requires toolkit
installation, spending, hardware procurement, production data, a pilot run,
distributed execution, or binary redistribution and obtain separate owner
authority. Do not claim SC1 completion without physical device evidence and the
required 24-hour single-device soak.
