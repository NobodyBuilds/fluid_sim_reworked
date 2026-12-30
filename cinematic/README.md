# Cinematic fluid controls

This branch starts from the published CUDA project at d69a0f7. The newer standalone interop renderer lives in a separate Windows checkout. The two integrations share the controls, scheduler and density readout.

## Published branch

Build using build_cuda.bat with the project's local MSVC, CUDA, GLAD, GLFW, GLM and Dear ImGui dependencies. These vendor folders are absent from GitHub. The build uses compute/diagnostics if the original compute/debug sources are absent. Open Render and choose Cinematic. The branch uses the native particle VBO for camera preview and the ray marcher's CUDA–OpenGL PBO for progressive output at window resolution. The original renderer modes remain available.

## Existing standalone Cinematic checkout

Keep the newer source files. To use its existing path tracer and interop, run these commands from the newer checkout in PowerShell. The worktree path must be unused. The installer validates the source layout and stops on a mismatch. It saves the original sources in a sibling folder before writing. Review the changes before building.

```powershell
git fetch origin cinematic-fluid-controls
git worktree add --detach ..\film-controls FETCH_HEAD
py ..\film-controls\cinematic\apply_local.py .
py ..\film-controls\cinematic\apply_local.py . --apply
git diff
.\build_cuda.bat
```

The standalone version uses the existing single-pass Ray Marcher as the interactive preview. The installer adds four headers, updates the session, panel and Space shortcut, and changes the field radius, threshold scaling and normal sampling. It leaves the standalone CUDA–OpenGL resources in place. Do not merge the older branch over the standalone source tree.

## Controls

- Setup and Pause freeze simulation. Start, Pause and Resume share one button and the Space key. Moving the camera while running pauses the session. Stop releases the Cinematic buffers and clears the counters, keeping the current particles and camera for the next Start.
- Resume continues a partial frame. Camera and image edits restart that frame from the same particle positions. Fluid edits take effect on the next physics tick. Back restores the prior mode, camera, lighting, substeps, fluid parameters and playback flags. Simulated particle motion is retained.
- High, Ultra, Extreme and Custom share one editable fluid profile. The stock image presets use 16, 64 and 256 samples and 4, 8 and 12 bounces. Fluid edits persist for the process lifetime. SPH and fixed-step long run are enabled during Cinematic, and automatic pressure adjustment is suspended.
- The field uses a support radius of 1.14 times h and an iso threshold of 0.78. Raise the threshold to thin bridges. Lower it if droplets disappear. The result depends on particle spacing and voxel size.
- The panel reports the maximum positive density error at the last substep of the latest simulated frame. A CUDA reduction on sorted particle density reads back a single scalar. No per-frame density copies or Cinematic tracing run in preview.

## Checks

Run from the branch root with Python 3 and g++.

```sh
g++ -std=c++17 cinematic/test_session.cpp -o session_test
./session_test
python cinematic/test_install.py
python cinematic/test_compression.py
```

The scheduler test uses a fake clock, particle solver and renderer. Installer fixtures cover dry run, backup, CRLF handling, mismatch rejection and repeated application. The CPU benchmark extracts the published kernel bodies, replaces CUDA intrinsics with scalar equivalents, initializes the unused fourth velocity delta, and uses a bounded direct grid with stable sorting. It runs 640 particles for 24 frames at 60 Hz with initial vertical velocity 0 or -70. It measures the worst 100 × max(0, density / rest density − 1) across all particles and substeps, which can exceed the live panel reading.

| Profile | Steps | Pressure | Near | XSPH | Rest peak | Impact peak | Impact max speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Published defaults | 3 | 170 | 40 | 0.018 | 83.6% | 97.3% | 321 |
| Lower stiffness | 16 | 500 | 40 | 0.14 | 40.6% | 57.7% | 318 |
| Low compression | 16 | 900 | 40 | 0.24 | 38.3% | 39.4% | 395 |

These are small CPU experiments. The selected profile had the lowest worst-case peak across the two scenes in the tested sweep. Stiffer pressure can produce faster impacts, and XSPH damps small-scale motion. Validate the preferred balance on the real CUDA scene. GPU compilation, interop and visual quality require a Windows machine with the project dependencies.

For a GPU check, record the original mode and settings. Enter Cinematic, move the camera and check that the frame and sample counters stay fixed. Start, pause during a sample, then resume without moving. Repeat after a camera change and check that the frame number stays fixed while samples restart. Change the fluid settings and cycle all four qualities. Confirm they persist, then use Back and compare the previous mode's values. Check the same splash from the same viewpoint in Ray Marcher and Cinematic.
