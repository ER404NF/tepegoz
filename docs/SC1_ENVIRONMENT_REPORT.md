# SC1 Environment Report

## Audit boundary

Audited and brought up locally on 2026-11-19 through 2026-11-21 in
Europe/Rome under the owner's zero-cost toolchain authorization. The work used
official Microsoft and NVIDIA installers, did not replace the GPU driver, and
did not reboot the host. Evidence is limited to the versions, device, shapes,
and tests recorded here.

## Host and installed toolchain

| Item | Verified value |
| --- | --- |
| Operating system | Windows 11 Home x64, version/build 10.0.26200 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,585,216,000 bytes reported memory |
| Compute capability | 8.9 |
| GPU driver | 617.42, WDDM; unchanged by this work |
| Visual Studio | Visual Studio Build Tools 2026 18.8.2, complete and launchable |
| MSVC | 19.51.36252.0 for x64; toolset directory 14.51.36231 |
| Windows SDK | 10.0.26100.0 |
| CUDA Toolkit | 13.4.3 installed at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4` |
| `nvcc` | 13.4.92 |
| CUDA Runtime headers | `CUDA_VERSION` and `CUDART_VERSION` 13040 (13.4) |
| cuBLAS/cuBLASLt headers | 13.8.0.4 |
| Compute Sanitizer | 2026.3.0.0, build 38855100 |
| CMake CUDA detection | NVIDIA 13.4.92; `CUDAToolkit` 13.4.92 |
| Local build tools | CLion-bundled CMake 3.30.5 and Ninja 1.12.1 |

The Visual Studio repair installed exactly
`Microsoft.VisualStudio.Workload.VCTools` and
`Microsoft.VisualStudio.Component.Windows11SDK.26100`. The CUDA network
installer selected `nvcc_13.4`, `crt_13.4`, `cudart_13.4`, `cublas_13.4`,
`cublas_dev_13.4`, `sanitizer_13.4`, and
`visual_studio_integration_13.4`. `nvvm_13.4` was then added because the first
compiler probe proved that `nvcc` lacked its required `cicc.exe` component.
Installer-selected dependencies such as CCCL were accepted only where required
by those components. Nsight, profilers, samples, documentation, another GPU
driver, CUDA 13.5, cloud resources, and paid software were not installed.

## Installer integrity

The Visual Studio bootstrapper SHA-256 was
`6A3058C089E2564CAC188178CF918D4CCA106EA007F04C9F8BC52D7F5D7FE20F`,
matching its Microsoft content-addressed URL, and its Authenticode signature
was valid for Microsoft Corporation. The CUDA 13.4.3 network installer MD5 was
`D6B3021287B34A014416FF6E99388D06`, matching NVIDIA's published checksum; its
SHA-256 was
`C4F4DCDE14545E878CDFA5769BAC46D751D64AD9F1476CB83B59BBBEC12EBF29`,
and its Authenticode signature was valid for NVIDIA Corporation.

Primary references:

- <https://learn.microsoft.com/visualstudio/install/workload-component-id-vs-build-tools>
- <https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/>
- <https://developer.download.nvidia.com/compute/cuda/13.4.3/docs/sidebar/md5sum.txt>

## Physical execution evidence

With `TEPEGOZ_ENABLE_CUDA=ON`, CMake selected
`engine/src/ml_backend_cuda.cu`; CUDA selection did not fall back to CPU. The
physical test enumerated the RTX 4060 Laptop GPU, reported capability 8.9,
allocated device memory, completed a byte-exact 257-byte H2D/synchronize/D2H
roundtrip, and rejected an impossible `SIZE_MAX` allocation while preserving
the empty output handle.

The FP32 row-major cuBLASLt test multiplied a 2x3 matrix by a 3x2 matrix and
matched both the known answer `[0, -8.25; 9.125, -4]` and the CPU reference.
The named comparison bounds are absolute tolerance `1e-5` plus relative
tolerance `1e-5`. An internal one-shot cuBLASLt failure seam proved that the
destination remains unchanged and all temporary descriptors/allocations are
cleaned sufficiently for the immediately following GEMM to succeed.
The Phase 4 dependency audit subsequently added device-side finite input/result
validation plus full-capacity staging. Physical tests reject NaN input, FP32
result overflow, and late numeric-status allocation failure while preserving
the destination and allowing the next GEMM to succeed.

The first Phase 4 conformance slice physically ran byte embedding gather and
deterministic repeated-index scatter-add plus LayerNorm forward/backward on the
same RTX 4060. Results matched the existing CPU tensor primitives within
absolute `2e-5` plus relative `2e-5`. Physical negative coverage rejected an
out-of-range index and a non-finite table, preserved the destination across a
forced temporary-allocation failure and an injected kernel failure, and then
reused the same backend successfully. LayerNorm backward uses one packed
transactional `dx`/`dgamma`/`dbeta` result allocation.

The next Phase 4 slice physically ran head-major multi-head causal attention
forward and backward, with stable causal softmax, on the same GPU. Results
matched the independent CPU backend oracle within absolute `2e-5` plus
relative `2e-5`. The tests cover multiple tokens and heads, exact masked future
isolation, packed `dQ`/`dK`/`dV`, single-token behavior, non-finite input and
intermediate rejection, oversized output tails, late scratch-allocation
failure, injected forward/backward execution failure, preservation, cleanup,
and immediate backend reuse. The CUDA path performs the attention computation
on device and never falls back to CPU.

The following Phase 4 slice physically ran checked FP32 residual addition on
the same GPU. Exact CPU and CUDA results match for a 2x3 matrix, including an
oversized destination tail. Coverage permits the two inputs to alias while
rejecting complete or partial output overlap, rejects non-finite inputs and
finite-input sums outside FP32 range, and preserves the complete destination
through a late temporary-allocation failure and an injected kernel failure.
The same backend then succeeds immediately, demonstrating bounded cleanup and
reuse. Residual backward uses this identical addition primitive for gradient
accumulation rather than introducing a duplicate API.

The next bounded slice physically ran ReLU forward/backward on the same GPU
and matched the CPU oracle exactly, including negative values, signed zero,
positive values, the zero-derivative convention, and an oversized destination
tail. Physical negative coverage rejects non-finite forward and backward
inputs and preserves the full destination across late temporary-allocation and
injected forward/backward execution failures before immediate successful reuse.
The CUDA implementation validates and computes on device without CPU fallback.

The following MLP-prerequisite slice physically ran row-wise FP32 bias addition
and matched the CPU oracle exactly. It covered broadcast behavior, oversized
tails, FP32 result overflow, late allocation and injected execution failures,
preservation, cleanup, and immediate reuse without CPU fallback.

CMake now discovers the CUDA Runtime and cuBLASLt DLL directories below the
selected Toolkit and injects them only into CUDA-enabled CTest children. From
a PowerShell process with every CUDA Toolkit entry removed from its parent
`PATH`, the complete backend set (`backend_tests`, `backend_model_tests`,
`cuda_backend_tests`, and `cuda_model_tests`) passed 4/4. The complete fresh
CUDA suites also ran without a manual shell `PATH` edit.

Fresh MSVC warnings-as-errors results:

| Configuration | Result |
| --- | --- |
| CPU-only Debug (MSVC and local MinGW GCC 13.1) | 24/24 CTests passed |
| CPU-only Release (MSVC and local MinGW GCC 13.1) | 24/24 CTests passed |
| CUDA Debug | 26/26 CTests passed |
| CUDA Release | 26/26 CTests passed |

Compute Sanitizer 2026.3 was rerun against `cuda_model_tests` with
`--tool memcheck --leak-check full --error-exitcode 99`. It returned 99 with
`Failed to initialize WDDM debugger interface` and `Device not supported`,
then reported zero instrumented allocations. That is not a clean memcheck and
is not represented as one. NVIDIA's current release notes support Windows
x86_64 and SM 7.5+ GPUs, which includes this SM 8.9 device; its Windows guide
requires `HKLM\SOFTWARE\NVIDIA Corporation\GPUDebugger\EnableInterface` as
DWORD 1. The key remains absent. The installed official action is
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\compute-sanitizer\EnableDebuggerInterface.bat`
and must be run by the user as Administrator before retesting. No registry,
driver, firmware, policy, or reboot-requiring change was made in this work.
The exact PowerShell action is:

```powershell
& 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\compute-sanitizer\EnableDebuggerInterface.bat'
```

Compute Sanitizer references:

- <https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/#windows-specific-behavior>
- <https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/#support>

The bundled Windows GCC lacks `libubsan`, so a local MinGW UBSan configuration
cannot link. The hosted Linux ASan/LSan/UBSan job remains the applicable
portable sanitizer gate for CPU code.

## Reboot state

No automatic reboot was performed. Visual Studio's final instance state says
no reboot is required, but Windows Installer events 1029/1038 record a deferred
restart for the updated Microsoft Visual C++ 2022 x86/x64 Minimum Runtime
14.52.37029, and pending rename operations remain. A manual reboot is
recommended after this bounded work; the compiler, linker, CPU tests, and CUDA
tests were usable before that reboot.

## Scope status

This closes the physical discovery/copy/FP32 GEMM checkpoint and the bounded
embedding, normalization, causal-attention, and residual-add portions of Phase
4 plus ReLU forward/backward only. SC1 remains **IN PROGRESS**, with Approval
and Release unset. MLP forward/backward composition and optimizer kernels,
complete FP32 model integration, mixed precision, performance claims,
end-to-end GPU train/resume/infer, clean
instrumented memcheck, long-run leak/soak evidence, and SC2-SC4 are not
complete.
