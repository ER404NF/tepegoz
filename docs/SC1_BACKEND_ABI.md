# SC1 Backend C ABI

## Scope

`engine/include/ml_backend.h` is the first backend-neutral C11 boundary for
SC1. It covers identity, capability queries, checked buffer sizes, buffer
lifetime, host/device copies, synchronization, row-major FP32 GEMM, and
deterministic fault injection. It does not yet expose tensors, streams,
general kernels, model operations, asynchronous execution, mixed precision,
or checkpoint encoding.

The public header contains no CUDA, cuBLASLt, C++, driver, or operating-system
types. The default build links a CUDA stub that returns `UNAVAILABLE` and
preserves caller outputs. CUDA requests never select CPU implicitly.

## Handles and ownership

### `ml_backend`

- Call `ml_backend_empty` before first use.
- `ml_backend_init` requires an exactly empty destination, an explicit kind,
  and a nonnegative device index. Success produces one live handle. Failure
  preserves the destination byte-for-byte.
- A live handle must not be copied, moved, zeroed, or mutated by the caller.
  Its underscore-prefixed fields are implementation-private storage.
- `ml_backend_free` succeeds only for a valid handle with no live buffers.
  Failure preserves the handle. Releasing an empty handle repeatedly succeeds.

### `ml_device_buffer`

- Call `ml_device_buffer_empty` before first use.
- A successful allocation creates a nonzero-size buffer owned by the exact
  backend-handle address supplied to `ml_device_buffer_alloc`.
- A live buffer must not be copied, moved, or freed through another backend.
- Successful free releases the allocation and returns the handle to the exact
  empty state. Freeing that empty handle again is a safe no-op.
- The owner backend cannot be released until every owned buffer is released.

These handles are not thread-safe. Concurrent access, asynchronous lifetime,
and cross-thread destruction are outside this ABI revision.

## Enumeration, identity, and precision

- `ml_backend_device_count` reports one logical CPU device and one deterministic
  mock device. CPU-only CUDA enumeration returns `UNAVAILABLE`; the opt-in CUDA
  build enumerates physical devices through the runtime without falling back.
- `ml_backend_device_info_at` accepts only an existing nonnegative index and
  commits `out_info` only on success.
- `ml_backend_identity` snapshots the selected backend kind, index, name,
  memory/capability metadata, and precision flags.
- `ml_backend_supports_precision` accepts exactly one of FP32, FP16, or BF16
  and commits the Boolean output only on success. CPU and mock currently
  advertise FP32 only.

Backend identity is part of future reproducibility records. Capability flags
must be queried; callers must not infer precision support from a device name.

## Buffer sizing and copies

- `ml_backend_buffer_size` checks `element_count * element_size` before
  multiplication. A zero element count is valid; a zero element size is not.
  Overflow and invalid arguments preserve `out_size_bytes`.
- Allocation rejects zero bytes, invalid/nonempty handles, exhausted allocation
  accounting, and backend allocation failure. Failure preserves the output
  handle.
- Copy validation proves `offset <= buffer_size` and
  `copy_size <= buffer_size - offset`, avoiding addition overflow.
- A zero-byte copy is a successful no-op and may use a null host pointer.
  A nonzero copy requires a nonnull host pointer.
- Host-to-device failures do not report partial success. The deterministic mock
  fails before modifying its buffer.
- Device-to-host copies use staging storage. The caller destination is changed
  only after the backend reports complete success, so allocation, backend, and
  synchronization-independent copy failures preserve it.
- `ml_backend_synchronize` is explicit even though CPU/mock operations are
  currently synchronous. Future asynchronous work must not weaken the current
  lifetime or failure contracts.

## FP32 GEMM

`ml_backend_gemm_f32` computes row-major `A[m x k] * B[k x n] -> C[m x n]`.
All dimensions are nonzero, all element and byte products are overflow checked,
all three buffers must be large enough and owned by the selected backend, and
the output must not alias either input. Failure preserves the output for every
validated and injected failure path. Success is synchronized before return.

CPU/mock use the C11 reference loop. CUDA uses independent row-major cuBLASLt
layouts, zero workspace, FP32 compute, and a fresh device result allocation.
After cuBLASLt, synchronization, and descriptor cleanup succeed, the old output
allocation is released and the private handle is replaced as the non-fallible
commit. The physical conformance bounds are absolute `1e-5` plus relative
`1e-5`; these are correctness tolerances, not a claim of cross-device bitwise
GEMM identity.

## Status model

The ABI distinguishes invalid arguments, invalid state, unavailable backend,
allocation failure, checked-size overflow, invalid device, copy failure,
synchronization failure, and general device error. Stable diagnostic strings
come from `ml_backend_status_to_string`.

`ml_backend_status_to_ml_status` provides a deliberately lossy bridge to the
older engine-wide status enum:

| Backend status family | Engine status |
| --- | --- |
| OK | `ML_STATUS_OK` |
| Invalid argument or device | `ML_STATUS_INVALID_ARGUMENT` |
| Invalid state or unavailable backend | `ML_STATUS_INVALID_STATE` |
| Allocation, overflow, copy, sync, device, unknown error | `ML_STATUS_ERROR` |

Callers that need actionable accelerator diagnostics must retain the backend
status rather than relying only on the lossy mapping.

## Deterministic mock backend

The mock backend uses host memory but has a distinct identity and explicit
one-operation fault selection. `ml_backend_mock_set_fault` resets operation
counters and fails the requested occurrence of allocation, H2D, D2H,
synchronization, or GEMM. `ml_backend_mock_reset_faults` clears the configured
fault and counters. Fault controls reject CPU/CUDA handles.

The mock proves host-side ownership and transactional behavior only. It is not
CUDA execution, GPU memory, concurrency, driver error, cuBLASLt, performance,
or physical-device evidence.

## Build contract

- `TEPEGOZ_ENABLE_CUDA` defaults to `OFF`.
- The off build compiles `ml_backend_cuda_stub.c` and has no CUDA dependency.
- The on configuration requires a CUDA compiler, CUDA Runtime, and cuBLASLt
  development targets. Missing prerequisites stop configuration clearly.
- The on build compiles the isolated C++17/CUDA translation unit
  `ml_backend_cuda.cu`, links CUDA Runtime and cuBLASLt, and registers the
  physical CUDA test. The public interface remains CUDA-free C.
- CUDA is never enabled implicitly and no failed CUDA request selects CPU.

## Verified tests

`engine/tests/backend_tests.c` covers status mapping, checked multiplication,
exact-empty validation, CPU/mock enumeration, invalid devices, unavailable
CUDA with output preservation, explicit identity and precision, byte-exact CPU
roundtrip, bounds rejection, wrong-owner rejection, live-buffer backend-free
rejection, safe repeated buffer/backend free, and fault-injected allocation,
H2D, D2H, synchronization, and GEMM behavior. It also covers the CPU known
answer, GEMM overflow/shape/alias rejection, and output preservation.

`engine/tests/cuda_backend_tests.c` physically covers device identity and
capability reporting, impossible-allocation cleanup, an exact 257-byte copy
roundtrip, the 2x3 by 3x2 FP32 cuBLASLt known answer, CPU comparison under the
named tolerances, invalid shapes, injected cuBLASLt failure/output preservation,
and successful reuse after cleanup. Fresh MSVC warnings-as-errors CPU-only
Debug/Release suites pass 23/23 each and CUDA Debug/Release suites pass 24/24
each. Compute Sanitizer and hosted compiler/sanitizer evidence remain separate
gates for the commit.
