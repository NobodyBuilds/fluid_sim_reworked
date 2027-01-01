# Fluid Simulation Rework

A real-time 3D fluid simulator built with CUDA and OpenGL. The simulation uses smoothed particle hydrodynamics (SPH). Switch between **Native** to see individual particles and **Ray Marcher** to see the fluid surface.

## What changed

| Area | Change | Contributor |
| --- | --- | --- |
| Spatial grid | Replaced the dynamic grid with a uniform grid based on the simulation bounds. CUB radix sort groups particles by cell so each neighbor search can read a contiguous range. | Keshav Sharma |
| Grid resizing | Allocated extra space along each axis so small changes to the bounds reuse existing GPU memory. | nobodyBuilds |
| Native particles | Packed particle data into a shared OpenGL buffer. Dense scenes can draw particles front to back to skip hidden fragments. | Codex |
| Ray Marcher | Skipped empty voxel tiles and limited rendering to screen rows that can contain fluid. CUDA writes pixels directly into an OpenGL buffer. | Codex |
| Render modes | Removed screen-space fluid rendering, Cinematic mode and recording. | Codex |
| Build and documentation | Replaced the Windows batch build with CMake, added Linux support and automatic MSVC selection, and updated this guide. | Codex |

## Performance

### Spatial grid at 60 FPS

The previous grid sustained about **75,000 particles**. The new grid sustained **125,000–130,000 particles** at the same frame rate, a **67–73% increase** in particle count (1.67–1.73×). This measures how many particles the full simulation can handle at 60 FPS.

### Rendering at 270,000 particles

These tests used a GeForce RTX 2050 at 1800 × 900 and excluded physics. In a comparison of the previous and optimized Native renderers, render time fell from 3.13 to 0.98 ms at a distance (**3.19×**) and from 8.29 to 1.44 ms up close (**5.76×**).

A separate test measured the effect of CUDA–OpenGL buffer sharing (interop) on median render time.

| Renderer | Interop off | Interop on | Speedup |
| --- | ---: | ---: | ---: |
| Native particles | 3.495 ms | 1.536 ms | **2.28×** |
| Ray Marcher | 2.360 ms | 1.412 ms | **1.67×** |

Each speedup is the earlier render time divided by the new one. The tests use different baselines, so the ratios cannot be multiplied to estimate an overall FPS gain.

## Build and run

Run the commands from the repository root. Both platforms need CMake 3.24 or newer, the NVIDIA CUDA Toolkit with `nvcc` on `PATH`, and a C++17 compiler supported by that toolkit. Use an NVIDIA GPU and driver that support CUDA and OpenGL 3.3 on the same device.

The first build needs Python 3 to generate GLAD unless a local copy is available. CMake reuses local dependencies and downloads missing Dear ImGui 1.91.1 headers and backends, GLM 1.0.2, the GLAD 0.1.36 generator and, on Windows, GLFW 3.4. The project also needs the source files in `imgui/` and `compute/debug/`.

### Windows

Install Visual Studio Build Tools with **Desktop development with C++**, including the x64 MSVC tools and Windows SDK. Run these commands in PowerShell.

```powershell
cmake -P build.cmake
.\build\fluid_sim.exe
```

The script sets up NMake and checks installed MSVC toolsets from newest to oldest. It selects the first one that can compile and link a CUDA program. If none work, check `build/nvcc-<version>.log` and install a compatible toolset alongside your current one. For a portable installation, use `cmake -DMSVC_ROOT=C:/path/to/Contents -P build.cmake`.

### Linux

Install the NVIDIA driver and CUDA Toolkit separately. On Ubuntu or Debian, install the build tools and graphics development packages, then check that CMake is at least 3.24 and `nvcc` is available.

```sh
sudo apt update
sudo apt install build-essential cmake python3 libglfw3-dev libglm-dev libgl1-mesa-dev
cmake --version
nvcc --version
```

Build and run from a graphical desktop session using the NVIDIA GPU.

```sh
cmake -P build.cmake
./build/fluid_sim
```

### Build options

The script builds Release by default and copies `sky.vert` and `sky.frag` beside the executable. Keep both shaders with the executable if you move it.

| Command | Purpose |
| --- | --- |
| `cmake -DCMAKE_CUDA_ARCHITECTURES=all -P build.cmake` | Target all architectures supported by the toolkit. By default, CMake uses the first GPU reported by `nvidia-smi` and falls back to 86. |
| `cmake -DCUDA_BUILD_JOBS=2 -P build.cmake` | Use two `nvcc` workers per source file. The default is one. |
| `cmake -DBUILD_DIR=build/alternate -P build.cmake` | Use a separate build directory when switching toolchains or generators. |

You can also use the standard CMake workflow on Linux or in a configured Windows developer shell.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
```
