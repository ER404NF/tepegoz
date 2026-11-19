# SC1 Environment Report

## Audit boundary

Audited locally on 2026-11-19 in Europe/Rome without installing, updating, or
modifying drivers, toolchains, SDKs, system settings, or hardware. The audit is
a point-in-time inventory, not proof that TEPEGOZ has executed on the GPU.

## Host and accelerator

| Item | Observed value | Interpretation |
| --- | --- | --- |
| Operating system | Windows 11 Home x64, version/build 10.0.26200 | Authorized Windows single-device development host |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU | Approved bring-up device only |
| Reported device memory | 8188 MiB | Approximately 8 GB; not enough to accept the 86.99M pilot shape without measurements |
| Compute capability | 8.9 | Ada-generation CUDA capability reported by the driver tools |
| Driver | 617.42, WDDM | Installed display/compute driver |
| `nvidia-smi` CUDA field | 13.4 | Driver API compatibility indicator, not an installed Toolkit version |
| Audit-time GPU use | About 1814 MiB by display/app processes | Not TEPEGOZ accelerator evidence |

## Development prerequisites

| Prerequisite | Observed state |
| --- | --- |
| `nvcc` | Not found |
| CUDA Toolkit directory | Not found under `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA` |
| CUDA registry record | Not found |
| `CUDA_PATH`, `CUDACXX`, `CUDAHOSTCXX` | Unset |
| cuBLASLt headers, import libraries, runtime DLLs | Not found |
| CLion CMake/Ninja | CMake 3.30.5 and Ninja 1.12.1 available |
| MinGW C compiler | CLion-bundled GCC 13.1.0 works when its `bin` directory is on `PATH` |
| MSVC compiler binary | `cl.exe` 19.51.36252 exists in Visual Studio Build Tools 2026 |
| MSVC developer environment | Incomplete/nonlaunchable; developer setup did not expose `cl.exe` |
| Windows SDK headers/libraries | Not found; only Catalogs/Redist were present |

The display driver and `nvidia-smi` CUDA field do not provide `nvcc`, CUDA
headers, CUDA Runtime development libraries, or cuBLASLt development files.
The existing MSVC compiler binary likewise does not constitute a usable CUDA
host toolchain without a launchable C++ environment and Windows SDK.

## Reproduced build behavior

The default strict-warning MinGW build configures with
`TEPEGOZ_ENABLE_CUDA=OFF`, compiles without CUDA dependencies, and passes all
23 Debug and all 23 Release CTests.

Requesting CUDA explicitly with:

```powershell
cmake -S . -B cmake-build-sc1-cuda-probe -G Ninja `
  -DTEPEGOZ_ENABLE_CUDA=ON
```

fails during configuration because CMake cannot find a CUDA compiler. The
diagnostic states that an NVIDIA CUDA Toolkit with `nvcc` is required and that
the CPU-only build remains available only by explicitly configuring CUDA off.
There is no silent CPU fallback.

## Compatibility assessment

NVIDIA's current Windows installation guide lists Visual Studio 2026/MSVC
195x as supported by CUDA 13.5. The installed R615-series 617.42 driver aligns
directly with the CUDA 13.4 driver branch; CUDA 13.x minor-version compatibility
does not by itself install development tools or prove compatibility with every
newer feature. A conservative future bring-up should use a Toolkit/driver/host
compiler combination checked against NVIDIA's then-current support tables,
with exact versions recorded before compilation.

Primary references:

- <https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/>
- <https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html>

## External prerequisite and stop condition

Physical CUDA discovery, copies, synchronization, cuBLASLt GEMM, mixed
precision, benchmarks, and soak testing are **BLOCKED** by missing development
prerequisites. The exact external action is an owner-authorized installation or
repair of:

1. a compatible NVIDIA CUDA Toolkit containing `nvcc`, CUDA Runtime development
   files, and cuBLASLt development files; and
2. a complete, launchable Visual Studio C++ build environment with a compatible
   Windows SDK.

No such installation or repair was authorized or performed. SC1 therefore
remains IN PROGRESS, with Approval and Release unset.
