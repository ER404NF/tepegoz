# SCALE-0 Owner Decision Request

## Recommendation

Approve a staged CUDA-first backend behind a C ABI: Linux production,
Windows single-device development, cuBLASLt/library kernels first, BF16 storage
with FP32 accumulation/master/Adam state after FP32 conformance, and NCCL only
in SC2. Preserve the current C11 CPU engine as the required oracle.

This request does not ask for Release, production data, distributed training,
or a large pretraining run. It asks for the scope authority needed to begin
SC1 single-device engineering.

## Evidence in one page

- CPU medium reference (`6x128`, context 64): forward 197.60 ms median,
  backward 208.29 ms, 64-token KV sampling 467.70 ms.
- Direct 64 KiB dataset load: 0.12 ms median; three-record manifest verify:
  0.18 ms. Model compute dominates these controlled fixtures.
- 86.99M-parameter, context-2048 pilot: 4.44 GB estimated peak with 16-bit
  parameter/activation storage but FP32 gradients/Adam; naïve attention alone
  is 1.41 GB. This excludes driver/library overhead.
- The same pilot's current monolithic Adam checkpoint would be about 1.04 GB,
  beyond TEZT v5's 20M-parameter/256 MiB limits.
- CUDA is the shortest library-first path; ROCm/HIP is the credible AMD
  alternative; SYCL and Vulkan carry materially higher portability/toolchain or
  custom-kernel burden.

## Decisions required

Record an explicit answer for every row. Recommended defaults are conservative
starting points, not implied authorization.

| Decision | Recommended default | Owner answer |
| --- | --- | --- |
| SC1 target model | Development up to 100M parameters; validate the 86.99M pilot shape | UNSET |
| Initial context | 2,048 tokens; do not promise 4K/8K before memory-efficient attention evidence | UNSET |
| Engineering token budget | Synthetic/governed fixtures only, up to 100M tokens for SC1 validation | UNSET |
| Pilot token budget | Cap at 1B tokens, separately approved after SC1 | UNSET |
| Wall-clock budget | 24-hour soak plus at most 7 days for a separately approved pilot | UNSET |
| Reliability target | No silent fallback; deterministic CPU oracle; restart from last accepted checkpoint; 24-hour single-device soak with zero leaks/non-finite state | UNSET |
| Hardware | One NVIDIA GPU with at least 24 GB for SC1; 48-80 GB preferred for margin | UNSET |
| Cost envelope | USD 0 authorized by this ADR; owner must set a hard purchase/cloud cap before provisioning | UNSET |
| Accelerator API | CUDA Runtime/Driver behind a repository-owned C ABI | UNSET |
| Vendor libraries | Permit cuBLASLt and narrowly selected CUDA libraries after license inventory | UNSET |
| C++ policy | Permit optional isolated CUDA/C++ translation units; keep CPU reference/public ABI C11 | UNSET |
| Custom kernels | Prohibit initially; allow only after library baseline profiling plus CPU conformance tests | UNSET |
| Distributed library | NCCL on Linux, but only in SC2 after SC1 approval | UNSET |
| Precision | FP32 oracle; BF16 storage with FP32 accumulation/master/Adam when supported; FP16 fallback with loss scaling | UNSET |
| Supported OS | CPU: current Linux/macOS/Windows matrix; accelerator: Linux production, Windows single-device development; no macOS accelerator claim | UNSET |
| Checkpoint direction | Authorize design of versioned sharded vNext; preserve TEZT v5 read compatibility | UNSET |
| Legal/vendor terms | Require review of CUDA redistribution/vendor terms before distributing binaries | UNSET |
| Data governance | No production corpus or pretraining until source/license/privacy/safety authority is documented in SC3 | UNSET |

## Credible alternatives

- Select ROCm/HIP if owned/approved AMD hardware and its exact compatibility
  matrix dominate. Use hipBLAS first and RCCL on Linux later.
- Select SYCL if cross-vendor source portability is mandatory and the owner
  accepts C++/plug-in/toolchain complexity; run a bounded oneMKL spike before
  committing.
- Select Vulkan only if vendor-neutral Windows/Linux deployment outweighs
  schedule and custom-kernel cost. It is not recommended for the first training
  backend.
- Select CPU-only to continue correctness research with no scale claim.

## Risks the decision does not remove

- No accelerator hardware or throughput was measured.
- Efficient attention, mixed-precision stability, device RNG, async ownership,
  sharded checkpoints, and distributed recovery remain unimplemented.
- The memory estimates exclude driver/library/allocator/communication overhead.
- Token budgets and FLOP estimates do not establish model quality.
- Hardware availability, pricing, procurement, cloud credentials, and legal
  acceptance are external owner gates.

## Suggested approval statement

> I approve the proposed SCALE-0 CUDA-first architecture in
> `SCALE0_ARCHITECTURE_OPTIONS.md`, with the decision-table answers recorded in
> `SCALE0_OWNER_DECISION_REQUEST.md`. This authorizes SC1 single-device backend
> engineering only. It does not set Release, authorize spending beyond the
> recorded cap, approve production data or pretraining, or approve SC2-SC4.

Do not use this statement until every UNSET owner answer is resolved.
