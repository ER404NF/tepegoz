# SC1 Environment Report

## Audit boundary

Audited and brought up locally on 2026-11-19 through 2026-11-20 in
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

Fresh MSVC warnings-as-errors results:

| Configuration | Result |
| --- | --- |
| CPU-only Debug | 23/23 CTests passed |
| CPU-only Release | 23/23 CTests passed |
| CUDA Debug | 24/24 CTests passed |
| CUDA Release | 24/24 CTests passed |

Compute Sanitizer 2026.3 initially reported zero leaked bytes but could not
establish valid memcheck evidence because the NVIDIA WDDM debugger interface
was disabled. Its installed `EnableDebuggerInterface.bat` requires an elevated
registry update; the UAC action was not accepted during this session. The
sanitizer gate therefore remains open and is not represented as a pass.

## Reboot state

No automatic reboot was performed. Visual Studio's final instance state says
no reboot is required, but Windows Installer events 1029/1038 record a deferred
restart for the updated Microsoft Visual C++ 2022 x86/x64 Minimum Runtime
14.52.37029, and pending rename operations remain. A manual reboot is
recommended after this bounded work; the compiler, linker, CPU tests, and CUDA
tests were usable before that reboot.

## Scope status

This closes the physical discovery/copy/FP32 GEMM bring-up checkpoint only.
SC1 remains **IN PROGRESS**, with Approval and Release unset. Transformer GPU
kernels, mixed precision, performance claims, end-to-end GPU train/resume/
infer, long-run leak/soak evidence, and SC2-SC4 are not complete.
