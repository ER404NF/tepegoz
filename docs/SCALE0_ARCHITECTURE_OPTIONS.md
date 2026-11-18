# ADR-SCALE-0: Scalable Backend Direction

**Status:** Accepted - bounded SC1 engineering authorized

**Date:** 2026-11-18

**Decider:** TEPEGOZ owner

## Context

The C11 CPU transformer is a verified correctness reference, not a viable
data-center training backend. Local profiling shows steep growth in forward,
backward, Adam, and autoregressive work. Checked accounting shows that the
reference's materialized attention probabilities dominate long-context memory.
The backend must preserve tokenizer/manifest/checkpoint identity and CPU
numerical-oracle tests without importing an external ML framework.

Current primary-source constraints include:

- NVIDIA's current CUDA documentation describes supported Windows and Visual
  Studio configurations; the installed toolkit version must be detected rather
  than inferred from the documentation version. cuBLAS documents
  mixed/narrow-precision matmul modes. NCCL packages and its optimized
  collectives are documented for Linux distributions.
  ([CUDA Windows guide](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html),
  [cuBLAS guide](https://docs.nvidia.com/cuda/cublas/index.html),
  [NCCL install guide](https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html))
- AMD documents ROCm compatibility for Linux and Windows and ships hipBLAS in
  both Core SDKs, while RCCL's packaged collective path is Linux.
  ([ROCm compatibility](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html),
  [hipBLAS installation](https://rocm.docs.amd.com/projects/hipBLAS/en/latest/install/install.html),
  [RCCL installation](https://rocm.docs.amd.com/projects/rccl/en/develop/install/installation.html))
- Intel's DPC++ compiler targets Windows/Linux and offers NVIDIA/AMD plug-ins,
  but oneCCL is Linux-only; oneMKL provides SYCL BLAS operations.
  ([DPC++ compiler](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html),
  [oneMKL reference](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-dpcpp/2026-2/overview.html),
  [oneCCL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneccl.html))
- Vulkan exposes cross-vendor compute but FP16 is a queried optional feature,
  not a universal guarantee. The Khronos loader is mostly Apache 2.0, while
  device drivers remain vendor components.
  ([Vulkan features](https://docs.vulkan.org/spec/latest/chapters/features.html),
  [Vulkan loader license](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/LICENSE.txt))
- CUDA redistribution is governed by NVIDIA's SDK EULA and attachment; ROCm
  components carry component-specific licenses. Legal review remains an owner
  gate rather than an engineering assumption.
  ([CUDA EULA](https://docs.nvidia.com/cuda/eula/contents.html),
  [ROCm licenses](https://rocm.docs.amd.com/en/latest/about/license.html))

Documentation availability does not prove that the owner has compatible
hardware, licenses, budget, or operational experience.

## Decision

Adopt an optional CUDA-first backend behind a stable C ABI, with Linux as the
production accelerator OS and Windows as a single-device developer target.
Start with cuBLASLt/library kernels and FP32 conformance; add BF16 storage with
FP32 accumulation/master/optimizer state after FP32 passes. Keep the C11 CPU
path unchanged as the oracle. Reserve NCCL for SC2 after single-device SC1 is
approved. Do not authorize custom fused kernels until profiling proves a
library baseline insufficient.

The owner accepted this decision on 2026-11-18 for SC1 single-device
engineering on the existing RTX 4060 Laptop GPU with 8 GB VRAM. The cost cap is
USD 0. CUDA installation, paid services, hardware purchases, pilot training,
production data, distributed execution, and binary redistribution remain
unauthorized. Physical support claims require measured execution.

## Options considered

| Dimension | CUDA + cuBLASLt/NCCL | ROCm/HIP + hipBLAS/RCCL | SYCL + oneMKL/oneCCL | Vulkan compute | CPU reference |
| --- | --- | --- | --- | --- | --- |
| Windows/Linux | CUDA development on both; NCCL production path Linux | Core HIP/hipBLAS on both for supported devices; RCCL Linux | Compiler on both; oneCCL Linux | Broad driver availability on both | Current matrix plus macOS |
| Hardware | NVIDIA only | AMD only | Intel first; plug-in dependence for NVIDIA/AMD | Cross-vendor, feature-dependent | Commodity CPU |
| GEMM/mixed precision | Mature cuBLASLt and Tensor Core paths | hipBLAS/rocBLAS and matrix-core paths | oneMKL; capability varies by target plug-in | Must build/select kernels; FP16 optional | FP32 only today |
| Custom kernels | CUDA C++ ecosystem and strong tools | HIP C++ ecosystem and ROCm tools | SYCL C++ portability layer | SPIR-V/GLSL compute; highest kernel burden | Plain C11, already verified |
| Profiling/debug | Nsight ecosystem | rocprof/rocgdb ecosystem | VTune/target-specific tools | Validation layers plus vendor profilers | Existing tests/timers |
| Distributed | NCCL, Linux | RCCL, Linux | oneCCL, Linux | No standard ML collective stack | Not a scale solution |
| Deterministic testing | CPU oracle plus backend tolerances/deterministic mode | Same | Same, plus plug-in variability | Same, with driver variability | Strongest current oracle |
| Checkpoint portability | Host canonical format possible; needs large/sharded vNext | Same | Same | Same | TEZT v5 limited to 20M params/256 MiB |
| Implementation complexity | Medium | Medium-high due current support breadth | High due C++/plug-in/toolchain surface | Very high; BLAS, attention, optimizer and collectives largely custom | Low, but cannot meet scale goals |
| Maintenance burden | Medium, vendor lock-in | Medium-high, narrower tested matrix | High, multi-vendor abstraction plus plug-ins | Highest, cross-driver kernel ownership | Low |

### Option A - CUDA-first (recommended)

Pros: shortest path to high-performance GEMM/mixed precision, established
single- and multi-GPU tools, and a clear library-first sequence. Windows can
support developer bring-up while Linux owns NCCL/distributed production.

Cons: NVIDIA lock-in; CUDA kernels normally require a C++ toolchain; NCCL is a
Linux operational dependency; EULA/redistribution and hardware cost need owner
approval.

### Option B - ROCm/HIP

Pros: credible AMD accelerator path, familiar CUDA-like kernel model, hipBLAS
on Windows/Linux, open-source-heavy component stack.

Cons: the supported hardware/OS matrix must be matched exactly; packaged RCCL
is Linux; Windows and distributed breadth are less aligned than the recommended
Linux CUDA target. Select this if AMD hardware availability or policy dominates.

### Option C - SYCL/oneAPI

Pros: single-source C++ model, oneMKL primitives, Windows/Linux compiler, and a
potential cross-vendor path through plug-ins.

Cons: plug-in capability/support becomes part of the product matrix; oneCCL is
Linux; it adds C++ and a larger toolchain abstraction without eliminating
vendor-specific performance work. It is a useful portability spike, not the
lowest-risk first scale backend.

### Option D - Vulkan compute

Pros: C-compatible host API, broad vendor/OS reach, open loader, explicit
resource control.

Cons: no standard high-level ML/collective stack; optional precision features;
substantial custom GEMM, attention, optimizer, scheduling, and tuning work;
driver-dependent determinism. It is inappropriate as the first production
training backend unless vendor neutrality is the overriding requirement.

### Option E - CPU-only continuation

Pros: preserves C11, portability, deterministic reference behavior, and the
existing evidence base.

Cons: measured execution and quadratic attention memory do not support the
pilot/candidate envelopes. It remains the oracle, not the scale backend.

## Retention analysis

| Component | Classification | Rationale/change |
| --- | --- | --- |
| Model/config public API | Reusable behind backend abstraction | Shape semantics remain; backend/device/precision capability must not leak into correctness config. |
| C11 tensor ownership | Numerical oracle; device storage requires replacement | Host ownership/failure contracts remain conformance model; device buffers need explicit async lifetime and synchronization. |
| Transformer math | Numerical oracle | Preserve exact reference; accelerated kernels use tolerances and deterministic test mode. |
| Tokenizer | Reusable unchanged | Byte-v1 identity is backend-independent. |
| TEZM manifest/policy | Reusable unchanged | Provenance/authentication and splits remain host-side control plane. |
| Logical shard sampler | Reusable behind loader abstraction | Ordering/identity semantics stay; O(source bytes) access needs indexed/prefetched replacement for throughput. |
| RNG streams | Numerical oracle; scale path requires extension | Current streams prove CPU resume; per-device/counter-based streams and global sample identity are required. |
| TEZT v5 checkpoint | Numerical oracle; requires replacement for scale | Canonical identity/migration principles stay; 20M/256 MiB limits and monolithic publication require versioned sharded format. |
| Training orchestration | Requires replacement for scale | Needs streams/events, accumulation, loss scaling, distributed scheduling, telemetry, and failure recovery. |
| Optimizers | Numerical oracle; backend abstraction | Equations/state identity stay; fused/sharded device update implementation needed. |
| Inference API | Reusable behind backend abstraction | Sampling semantics stay; device logits/transfers and batching require new execution path. |
| KV cache | Reusable as layout oracle; device layout replacement | Logical layer/head/position/head-dim contract stays; paged/device-efficient layout and invalidation needed. |
| Checkpoint/tokenizer/manifest tests | Reusable unchanged plus conformance | Continue on CPU; add backend equivalence, mixed-precision tolerance, device fault/leak tests. |
| CPU build targets | Reusable unchanged | Must remain supported and independent of accelerator SDK installation. |

## Consequences of the recommendation

- The repository gains an optional C++/CUDA build boundary but the reference
  engine and public correctness contracts remain C11.
- Linux becomes the only recommended distributed production target; Windows is
  limited to single-device development unless later evidence expands it.
- BF16 is preferred only on hardware that supports it efficiently; FP32 remains
  the oracle and FP16 is fallback with loss scaling.
- A vNext large/sharded checkpoint ADR is required before models above the TEZT
  limits can be trained or resumed credibly.
- Memory-efficient attention is mandatory before the long-context envelopes;
  copying the reference attention arena to a device is rejected.
- Vendor lock-in, hardware cost, legal terms, and C++ policy are accepted only
  if the owner explicitly approves them.

## Exit criterion

Satisfied on 2026-11-18 by the explicit answers in
`SCALE0_OWNER_DECISION_REQUEST.md`. SCALE-0 evidence and Approval are COMPLETE
and APPROVED; Release remains UNSET. SC1 is IN PROGRESS. SC2-SC4 remain
deferred and this decision supplies no evidence of physical CUDA execution.
