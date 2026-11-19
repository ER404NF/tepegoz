# SC1 Execution Plan

## Status and authority

SC1 is **IN PROGRESS**. It is not complete, approved, or released. SCALE-0
authorizes bounded single-device CUDA-first engineering on the existing RTX
4060 Laptop GPU, with USD 0 additional spend and synthetic or explicitly
governed fixtures. It does not authorize toolkit installation, hardware or
cloud purchases, production data, pilot training, distributed execution,
binary redistribution, or SC2 work.

The current host does not have a CUDA Toolkit or a complete launchable MSVC
C++/Windows SDK environment. Physical CUDA work therefore stops at the
external prerequisite. The CPU-safe ABI and deterministic mock backend can
continue without broadening authority.

## Ordered delivery

| Phase | Deliverable | Required evidence | Current state |
| --- | --- | --- | --- |
| 1A | Environment audit and explicit build gate | Hardware, driver, compiler, Toolkit, cuBLASLt and host-toolchain inventory; CPU-default configure; requested-CUDA failure | COMPLETE for the audited host |
| 1B | Backend-neutral C ABI | Explicit enumeration/selection, identity/capabilities, checked byte sizing, allocation/free, H2D/D2H, synchronization and status mapping | IMPLEMENTED; local Debug/Release verified |
| 1C | Deterministic fault backend | Allocation, H2D, D2H and synchronization failures with output/state preservation | IMPLEMENTED; local Debug/Release verified |
| 2 | Optional CUDA runtime adapter | Physical device discovery, allocation/copy/sync, exact status translation, no CPU fallback | BLOCKED on separately authorized Toolkit/host-toolchain setup |
| 3 | FP32 cuBLASLt GEMM | CPU known-answer and tolerance comparison, invalid-shape and fault coverage, benchmark identity | NOT STARTED |
| 4 | FP32 model operations | Embedding, normalization, attention, MLP, forward/backward and Adam conformance | NOT STARTED |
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

Obtain explicit owner confirmation before installing or repairing the NVIDIA
CUDA Toolkit and Visual Studio C++/Windows SDK prerequisites. After those
prerequisites exist, re-audit exact versions, implement the isolated CUDA
adapter, and begin with physical discovery plus a byte-exact H2D/D2H roundtrip.
