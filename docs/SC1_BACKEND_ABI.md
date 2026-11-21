# SC1 Backend C ABI

## Scope

`engine/include/ml_backend.h` is the first backend-neutral C11 boundary for
SC1. It covers identity, capability queries, checked buffer sizes, buffer
lifetime, host/device copies, synchronization, row-major FP32 GEMM, byte
embedding gather/scatter-add, row-wise LayerNorm forward/backward, multi-head
causal attention forward/backward, checked residual addition, ReLU
forward/backward, row-wise bias addition, and deterministic fault injection.
It does not yet expose general tensor views, streams, asynchronous execution,
mixed precision, or checkpoint encoding.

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
the output must not overlap either input, including partial overlap. Failure
preserves the output for every validated and injected failure path. Inputs and
results must be finite FP32 values. Success is synchronized before return.

CPU/mock compute into staging storage with double intermediates and reject a
final value outside finite FP32 range before committing the result prefix.
CUDA uses independent row-major cuBLASLt layouts, zero workspace, FP32 compute,
device-side finite input/result validation, and a fresh full-capacity device
result allocation. After validation, cuBLASLt, synchronization, descriptor
cleanup, and numeric-status cleanup succeed, the old output allocation is
released and the private handle is replaced as the non-fallible commit. The
physical conformance bounds are absolute `1e-5` plus relative `1e-5`; these are
correctness tolerances, not a claim of cross-device bitwise GEMM identity.

If an output buffer is larger than the required result prefix, transactional
staging preserves the buffer's full allocation and unchanged tail. A successful
operation overwrites only the documented result bytes; a later operation may
therefore continue to rely on the public `size_bytes` capacity.

## FP32 embedding and LayerNorm

`ml_backend_embedding_lookup_f32` gathers byte-indexed rows from a finite
`table_rows x width` FP32 table. `table_rows` is limited to 1..256 to match the
approved byte-token transformer contract. `ml_backend_embedding_backward_f32`
scatter-adds finite gradients into a finite table and processes repeated token
indices in deterministic input order. Every dimension and byte product is
checked; buffers must be large enough and owned by the exact backend; outputs
must not alias inputs. Invalid indices, non-finite values, size/ownership
errors, allocation faults, and injected execution faults preserve the output.
Oversized outputs follow the same full-capacity staging rule as GEMM: kernels
replace only the result prefix and preserve all remaining bytes.

`ml_backend_layernorm_f32` implements row-wise population-variance LayerNorm
with finite positive epsilon and finite FP32 inputs/results. Backward uses the
same recompute contract as the CPU reference. Its single output allocation is
packed as `dx [rows x columns]`, then `dgamma [columns]`, then `dbeta
[columns]`; `ml_backend_layernorm_backward_layout` returns checked byte
offsets and total size. Packing is deliberate: three independently owned
device outputs could not provide an atomic commit after a later release or
copy failure. One fresh allocation lets validation and kernels complete and
synchronize before one private handle swap commits all gradients together.

CPU/mock dispatch through the existing C11 tensor primitives using staging
storage. CUDA uses isolated kernels with device-side finite/index/result
validation, fresh result storage, explicit launch checks, and device
synchronization. Physical comparisons use absolute `2e-5` plus relative
`2e-5`; the slightly wider bound than GEMM covers GPU/CPU reduction rounding
in LayerNorm while remaining well below model-level acceptance tolerances.

## FP32 causal attention

`ml_backend_causal_attention_f32` implements scaled-dot-product causal
attention over head-major FP32 buffers shaped
`[batch_size, n_heads, sequence_length, d_model / n_heads]`. All dimensions
are positive, `d_model` must be exactly divisible by `n_heads`, and every
count and byte product is checked before allocation or launch. Each batch/head
group is independent. Scores use the `1 / sqrt(d_head)` scale and a stable
row-wise softmax over keys `0..query`; later keys have exact zero probability.

Backward recomputes those probabilities and returns one checked packed buffer:
`dQ`, followed by `dK`, followed by `dV`, each with the forward input shape.
`ml_backend_causal_attention_backward_layout` reports both offsets and the
total byte count. Packing makes the three gradients one transaction: finite
validation, scratch allocation, execution, synchronization, and numeric checks
all finish before a single private handle swap commits the result. Forward and
backward outputs must not overlap any input, including partial overlap, and
oversized destination tails retain their prior bytes.

CPU/mock use an independent deterministic C11 reference loop. CUDA computes
probabilities, outputs, score gradients, and Q/K/V gradients entirely on the
device; it does not copy model values to the host or fall back to CPU. CUDA
scratch probabilities and score gradients are released on every path while
the original failure status is retained. Physical forward/backward comparison
uses absolute `2e-5` plus relative `2e-5`, matching the reduction tolerance
used by the preceding FP32 model-operation slice.

## FP32 residual addition

`ml_backend_residual_add_f32` performs one elementwise matrix addition and is
the authoritative primitive for both forward residual connections and backward
gradient accumulation. Rows and columns are positive and byte sizing is checked
before dispatch. Both inputs must be finite, backend-owned FP32 buffers. They
may alias each other, including being the same buffer; the output must not
overlap either input, including partial overlap. Every sum must fit finite
FP32.

CPU/mock compute into staging storage before copying the required prefix. CUDA
copies the output's complete advertised allocation to fresh device storage,
validates and computes on device, explicitly synchronizes, and commits by one
private handle swap. On every validation, numeric, allocation, execution, or
synchronization failure, the original output prefix and oversized tail remain
unchanged. A separate backward entry point is unnecessary because residual
backward is identity routing plus the same checked accumulation operation.

## FP32 ReLU

`ml_backend_relu_f32` is an out-of-place ReLU over one finite, backend-owned
matrix. `ml_backend_relu_backward_f32` consumes the finite pre-activation and
finite upstream gradient and returns the upstream value only where the
pre-activation is strictly positive. Forward returns positive zero for both
signed zero inputs, and backward defines the derivative at zero as zero. This
matches the existing transformer graph and does not introduce GELU or another
activation.

Backward inputs may alias each other. Each output must not overlap any input,
including partial overlap. CPU/mock stage the result prefix. CUDA stages the
complete advertised destination, validates inputs and computes on device,
explicitly synchronizes, and commits by one private handle swap. Validation,
allocation, execution, numeric, or synchronization failure preserves the
original output prefix and oversized tail.

## FP32 row-wise bias addition

`ml_backend_bias_add_f32` broadcasts a finite `[columns]` bias across a finite
`[rows, columns]` matrix. Both inputs are read-only and may alias each other;
the output must not overlap either input. Every sum must fit finite FP32.
CPU/mock and CUDA stage the result before commit, CUDA validates and computes
on device, and every failure preserves the complete advertised output capacity.
This is a verified MLP building block, not yet complete MLP composition.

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
synchronization, GEMM, embedding, or LayerNorm work.
The model-operation selector also covers causal-attention forward/backward,
residual addition, and ReLU forward/backward.
`ml_backend_mock_reset_faults` clears the configured fault and counters. Fault
controls reject CPU/CUDA handles.

The mock proves host-side ownership and transactional behavior only. It is not
CUDA execution, GPU memory, concurrency, driver error, cuBLASLt, performance,
or physical-device evidence.

## Build contract

- `TEPEGOZ_ENABLE_CUDA` defaults to `OFF`.
- The off build compiles `ml_backend_cuda_stub.c` and has no CUDA dependency.
- The on configuration requires a CUDA compiler, CUDA Runtime, and cuBLASLt
  development targets. Missing prerequisites stop configuration clearly.
- On Windows the on configuration discovers the Toolkit runtime DLL
  directories and prepends them only to registered CTest child environments.
  A clean parent shell therefore does not need a manual CUDA `PATH` edit.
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
answer, GEMM overflow/shape/complete-and-partial-alias rejection, and output
preservation. GEMM tests also cover non-finite inputs/results, host staging
allocation failure, late CUDA numeric-status allocation failure, cleanup, and
reuse.

`engine/tests/cuda_backend_tests.c` physically covers device identity and
capability reporting, impossible-allocation cleanup, an exact 257-byte copy
roundtrip, the 2x3 by 3x2 FP32 cuBLASLt known answer, CPU comparison under the
named tolerances, invalid shapes, injected cuBLASLt failure/output preservation,
and successful reuse after cleanup. `backend_model_tests` adds CPU/mock known
answers, packed-layout checks, bad dimensions/indices, overflow, malformed and
wrong-owner handles, undersized buffers, complete/partial aliases, non-finite
rejection, allocation/execution faults, preservation, and reuse. It includes
exact causal-attention forward/backward fixtures, multi-head isolation, exact
masked-gradient behavior, single-token forward/backward, and residual known
answers including input-input aliasing. ReLU fixtures cover signed zero, the
zero derivative, backward input aliasing, overlap rejection, and preservation.
`cuda_model_tests` compares physical embedding, LayerNorm, causal-attention
forward/backward, residual addition, and ReLU forward/backward against the CPU
oracle, verifies causal future-token isolation and oversized tails, then
exercises non-finite intermediates, late temporary-allocation failure, injected
execution failure, cleanup, and reuse.
Fresh MSVC and local GCC warnings-as-errors CPU-only Debug/Release suites pass
24/24 each; physical CUDA Debug/Release suites pass 26/26 each. Compute
Sanitizer instrumentation and hosted compiler/sanitizer evidence remain
separate gates for the commit.
