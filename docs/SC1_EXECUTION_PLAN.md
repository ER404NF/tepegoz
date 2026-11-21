# SC1 Execution Plan

## Status and authority

SC1 is **IN PROGRESS**. It is not complete, approved, or released. SCALE-0
authorizes bounded single-device CUDA-first engineering on the existing RTX
4060 Laptop GPU, with USD 0 additional spend and synthetic or explicitly
governed fixtures. The owner separately authorized the zero-cost Visual Studio,
Windows SDK, and CUDA 13.4 toolchain repair on 2026-11-19. It does not authorize
hardware or cloud purchases, production data, pilot training, distributed
execution, binary redistribution, or SC2 work.

## Ordered delivery

| Phase | Deliverable | Required evidence | Current state |
| --- | --- | --- | --- |
| 1A | Environment audit and explicit build gate | Hardware, driver, compiler, Toolkit, cuBLASLt and host-toolchain inventory; CPU-default configure; requested-CUDA failure | COMPLETE for the audited host |
| 1B | Backend-neutral C ABI | Explicit enumeration/selection, identity/capabilities, checked byte sizing, allocation/free, H2D/D2H, synchronization and status mapping | IMPLEMENTED; local Debug/Release verified |
| 1C | Deterministic fault backend | Allocation, H2D, D2H and synchronization failures with output/state preservation | IMPLEMENTED; local Debug/Release verified |
| 2 | Optional CUDA runtime adapter | Physical device discovery, allocation/copy/sync, exact status translation, no CPU fallback | IMPLEMENTED; physical Debug/Release verified |
| 3 | FP32 cuBLASLt GEMM | CPU known-answer and tolerance comparison, invalid-shape and fault coverage, benchmark identity | IMPLEMENTED; finite boundaries and transactional staging verified |
| 4 | FP32 model operations | Embedding, normalization, attention, MLP, forward/backward and Adam conformance | IN PROGRESS; embedding, LayerNorm, causal attention, residual add, ReLU, and row-wise bias add verified |
| 5 | Mixed precision | BF16 capability gate, FP32 accumulation/master/Adam state; explicit FP16 loss scaling fallback | NOT STARTED |
| 6 | End-to-end single-device evidence | Train/resume/infer, checkpoint compatibility, determinism envelope, leaks, non-finite rejection, measurements and 24-hour soak | NOT STARTED |

SC2 remains deferred until SC1 has complete physical single-device evidence and
separate owner approval.

## Phase 1 contracts

- CPU-only remains the default configuration. `TEPEGOZ_ENABLE_CUDA=OFF` does
  not require CUDA headers, libraries, runtime DLLs, C++, or a GPU.
- Backend selection is explicit. A CUDA request returns `UNAVAILABLE` in a
  CPU-only build and never substitutes the CPU backend.
- A backend handle is initialized only from its exact empty state and must not
  be copied or moved while live. A device buffer belongs to exactly one live
  backend handle.
- Byte counts use checked `size_t` multiplication. Allocation rejects zero
  bytes, overflow, nonempty destinations, and invalid backends.
- Copy ranges are bounds checked without wraparound. Failed device-to-host
  copies preserve the caller destination. Mock failed host-to-device copies
  preserve the existing device bytes.
- A backend cannot be released while it owns live buffers. Successful buffer
  release empties the handle; releasing an empty buffer or backend is a safe
  no-op.
- CPU and mock advertise FP32 only. Precision capability is queried rather
  than inferred from backend kind.
- CUDA-specific types and headers must remain outside public C headers.
- FP32 embedding, LayerNorm, causal attention, and residual-add operations use
  backend-owned buffers and CPU reference computations as the numerical oracle. Their
  validation, numerical, allocation, and injected-device failures preserve
  outputs. LayerNorm backward commits one packed `dx`/`dgamma`/`dbeta` buffer;
  causal-attention backward similarly commits packed `dQ`/`dK`/`dV`, giving
  each multi-output operation one non-failing handle-swap commit point.
- Causal attention uses head-major `[batch, head, sequence, d_head]` storage,
  requires exact `d_model / n_heads` divisibility, isolates every batch/head,
  and applies the causal mask before stable row-wise softmax. Masked future
  positions contribute neither probability nor backward gradient.
- Residual addition permits its two finite inputs to alias, rejects any output
  overlap, validates finite FP32 sums, and preserves the complete advertised
  output allocation on failure. The same operation is the checked backward
  gradient-accumulation primitive.
- ReLU forward/backward uses the existing transformer's strict-positive gate,
  defines the derivative at zero as zero, accepts aliased backward inputs, and
  preserves the complete output allocation on failure.
- Row-wise bias addition checks finite matrix/vector inputs and finite broadcast
  sums, rejects output overlap, and preserves the full output on failure.

The detailed function-by-function rules are in `SC1_BACKEND_ABI.md`.

## Verification sequence

Each bounded backend change must pass, in order:

1. the focused `backend_tests` target under strict warnings;
2. fresh Debug and Release builds with CUDA disabled;
3. all registered CTests and the aggregate smoke/gate tests;
4. a configure with `TEPEGOZ_ENABLE_CUDA=ON`, which must either discover all
   required prerequisites or fail with a precise error and no fallback;
5. applicable ASan, LSan, and UBSan jobs;
6. the complete hosted portability matrix after commit and push.

Physical CUDA tests, cuBLASLt GEMM, device benchmarks, and soak evidence are
mandatory before SC1 can be presented for approval. CPU/mock tests do not
substitute for those results.

## Immediate next action

Phase 4 now covers byte embedding gather/scatter-add, LayerNorm, causal
attention forward/backward, and residual addition on CPU, mock, and the
physical RTX 4060. ReLU forward/backward is also verified. Continue in
dependency order with MLP forward/backward composition, optimizer coverage,
and complete FP32 model integration. In parallel, the user must run
the installed NVIDIA WDDM debugger-interface script as Administrator before a
genuinely instrumented Compute Sanitizer memcheck can be obtained. Do not begin
mixed precision or SC2. SC1 remains in progress until all remaining model
operations, end-to-end GPU workflows, benchmarks, and soak evidence satisfy
the roadmap and receive separate owner approval.
