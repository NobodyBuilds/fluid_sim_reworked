# Cinematic fluid controls

Choose **Render → Cinematic**. Space toggles Start, Pause and Resume. Stop clears samples, releases the Cinematic allocations and returns to setup. It keeps the current particle positions and camera.

- Setup and Pause show a single-pass Ray Marcher preview through the existing CUDA–OpenGL interop path. The preview matches the output aspect ratio. The simulator and Cinematic lighting, field construction and sample passes are idle.
- Starting enables fixed-step physics. Each simulated frame is held until all samples finish. Moving the camera automatically pauses. Resuming a partial exposure preserves its samples unless the camera or image parameters changed. An image change re-renders the current particle state.
- All four image quality presets share one editable fluid profile. Edit it in setup or while paused. Changes apply on the next physics tick. High, Ultra and Extreme use 16, 64 and 256 samples respectively. Custom exposes sample count, bounces, voxel size and march step.
- **Back** restores the original Native or Ray Marcher settings, camera, lighting and playback flags. It retains simulated particle motion. The Cinematic settings persist during the process lifetime. SPH is enabled and automatic pressure adjustment is suspended in Cinematic.
- The default surface radius is 1.14 times the smoothing length. The iso threshold is 0.78. Reduce the radius or raise the threshold to separate thin bridges. Reverse those adjustments if sheets develop holes.
- The compression readout matches the debug panel's mean absolute density error divided by particle density. Peak is the largest positive density error divided by rest density. Both use the last substep. A GPU reduction returns only eight bytes per simulated frame.

## GPU regression check

Build on Windows with the project's MSVC, CUDA, GLAD, GLFW, Dear ImGui and GLM dependencies. The vendor directories are local. If the original debug module is absent the build script uses the diagnostics fallback.

```powershell
.\build_cuda.bat
Push-Location build
.\fluid_sim.exe --cinematic-test
Pop-Location
```

The optional check opens a hidden GL context, exercises the GPU solver, interop, timing and state changes, then exits. The benchmark uses 50,000 particles and samples every third frame for 90 frames per configuration. The benchmark alone reads back full density buffers.

| Profile | Substeps | Stiffness | Near pressure | XSPH | Mean compression | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original defaults | 3 | 170 | 40 | 0.018 | 5.403% | 114.952% |
| Lower stiffness | 16 | 1200 | 15 | 0.14 | 0.915% | 26.772% |
| Low compression | 16 | 5000 | 15 | 0.14 | 0.263% | 23.180% |

Results are from an RTX 2050 on the default scene. Low compression had the lowest average among the configurations tested. Higher stiffness can change rebound and splash behavior. Check the live readings when changing particle spacing, gravity, rest density or the timestep.
