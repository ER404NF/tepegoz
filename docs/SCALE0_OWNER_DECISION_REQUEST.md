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

## Recorded owner decisions

The owner recorded these answers on 2026-11-18. They authorize SC1
single-device engineering only.

| Decision | Recommended default | Owner answer |
| --- | --- | --- |
| SC1 target model | Development up to 100M parameters; validate the 86.99M pilot shape | Existing RTX 4060 Laptop GPU bring-up; begin small and at or below the 20M-parameter checkpoint limit. The 86.99M shape is not physically accepted without suitable hardware evidence. |
| Initial context | 2,048 tokens; do not promise 4K/8K before memory-efficient attention evidence | Architecture target 2,048; bring up 128, 256 and 512 first and increase only with measured memory evidence. |
| Engineering token budget | Synthetic/governed fixtures only, up to 100M tokens for SC1 validation | APPROVED exactly as recommended; not production pretraining authority. |
| Pilot token budget | Cap at 1B tokens, separately approved after SC1 | No pilot authorized. A later proposal may request at most 1B tokens with separate hardware, cost and data approval. |
| Wall-clock budget | 24-hour soak plus at most 7 days for a separately approved pilot | Ordinary tests plus one local single-device soak up to 24 hours. No seven-day run. |
| Reliability target | No silent fallback; deterministic CPU oracle; restart from last accepted checkpoint; 24-hour single-device soak with zero leaks/non-finite state | APPROVED, including explicit backend identity, transactional failures and no silently accepted NaN/Inf. |
| Hardware | One NVIDIA GPU with at least 24 GB for SC1; 48-80 GB preferred for margin | Existing NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM, compute capability 8.9 for bring-up only. No purchase or cloud provisioning. |
| Cost envelope | USD 0 authorized by this ADR; owner must set a hard purchase/cloud cap before provisioning | USD 0; existing hardware and free tooling only. No billable trial or service. |
| Accelerator API | CUDA Runtime/Driver behind a repository-owned C ABI | APPROVED; detect and document the actually installed toolkit. Toolkit installation requires separate confirmation. |
| Vendor libraries | Permit cuBLASLt and narrowly selected CUDA libraries after license inventory | APPROVED after exact version, linkage, redistribution, isolation and CPU-only behavior are documented. |
| C++ policy | Permit optional isolated CUDA/C++ translation units; keep CPU reference/public ABI C11 | APPROVED exactly as recommended. |
| Custom kernels | Prohibit initially; allow only after library baseline profiling plus CPU conformance tests | Prohibited initially; later use also requires written rationale, deterministic/failure tests and material benchmark benefit. |
| Distributed library | NCCL on Linux, but only in SC2 after SC1 approval | Reserved for SC2; no distributed SC1 implementation. |
| Precision | FP32 oracle; BF16 storage with FP32 accumulation/master/Adam when supported; FP16 fallback with loss scaling | FP32 first; BF16 only if actual device/toolkit support is correct; FP16 fallback with explicit loss scaling. |
| Supported OS | CPU: current Linux/macOS/Windows matrix; accelerator: Linux production, Windows single-device development; no macOS accelerator claim | APPROVED; no macOS accelerator or distributed Windows claim. |
| Checkpoint direction | Authorize design of versioned sharded vNext; preserve TEZT v5 read compatibility | Planning and implementation authorized; preserve v5 reads and retain the current implementation until migration/corruption tests pass. |
| Legal/vendor terms | Require review of CUDA redistribution/vendor terms before distributing binaries | Toolkit engineering use approved; accelerator binary/vendor-library distribution is not approved. |
| Data governance | No production corpus or pretraining until source/license/privacy/safety authority is documented in SC3 | Synthetic and explicitly governed fixtures only; production corpus and pretraining remain unauthorized. |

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

- The approved local GPU has not yet been exercised by TEPEGOZ; no accelerator
  throughput, memory or stability result is established.
- Efficient attention, mixed-precision stability, device RNG, async ownership,
  sharded checkpoints, and distributed recovery remain unimplemented.
- The memory estimates exclude driver/library/allocator/communication overhead.
- Token budgets and FLOP estimates do not establish model quality.
- Hardware availability, pricing, procurement, cloud credentials, and legal
  acceptance are external owner gates.

## Recorded approval

The owner approved the CUDA-first SCALE-0 architecture on 2026-11-18 under the
answers above. This authorizes SC1 single-device engineering only. It does not
set Release, authorize spending or toolkit installation, approve SC1
completion, approve production data or pretraining, or approve SC2-SC4.
