@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "gpu_arch="
if not defined CUDA_BUILD_JOBS set "CUDA_BUILD_JOBS=1"
if /i "%~1"=="all" set "gpu_arch=all"
if /i "%~1"=="/?" goto usage
if not "%~1"=="" if /i not "%~1"=="all" goto invalid_args
if not "%~2"=="" goto invalid_args

pushd "%~dp0" || exit /b 1
set "failure=The CUDA Toolkit was not found. Install CUDA or set CUDA_PATH."
set "nvcc=nvcc.exe"
if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "nvcc=%CUDA_PATH%\bin\nvcc.exe"
"%nvcc%" --version >nul 2>&1 || goto failed
if not defined gpu_arch (
    for /f "tokens=1,2 delims=." %%A in ('nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader 2^>nul ^| findstr /r /x "[0-9][0-9]*\.[0-9]"') do (
        if not defined gpu_arch set "gpu_arch=sm_%%A%%B"
    )
)
if not defined gpu_arch set "gpu_arch=sm_86"

set "failure=The MSVC x64 C++ tools were not found. Install the Desktop development with C++ workload."
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" (
    where /q cl.exe && goto compiler_ready
)
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" goto failed
set "vcvars="
for /f "delims=" %%I in ('call "%vswhere%" -latest -products * -version "[16.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find VC\Auxiliary\Build\vcvars64.bat') do set "vcvars=%%I"
if not defined vcvars goto failed
call "%vcvars%" || goto failed
where /q cl.exe || goto failed

:compiler_ready
set "glfw=..\glfw-3.4.bin.WIN64"
set "imgui=..\imgui-1.91.1"
set "failure=Could not create or enter the build directory."
if not exist build\ mkdir build || goto failed
pushd build || goto failed
set "debug_dir=..\compute\diagnostics"
if exist "..\compute\debug\debug.cu" if exist "..\compute\debug\debug.cuh" set "debug_dir=..\compute\debug"
set "TEMP=%CD%"
set "TMP=%CD%"

set "host_flags=/nologo /MD /O2 /GL /DNDEBUG /DNOMINMAX /DGLFW_INCLUDE_NONE /utf-8"
set "failure=Compiling GLAD failed."
cl %host_flags% /c /Fo:glad.obj "..\glad\src\glad.c" /I"..\glad\include" || goto build_failed

set "failure=Compiling Dear ImGui failed."
cl %host_flags% /std:c++17 /EHsc /MP /c ^
    /I"%imgui%" /I"%glfw%\include" ^
    "%imgui%\imgui.cpp" "%imgui%\imgui_draw.cpp" "%imgui%\imgui_tables.cpp" ^
    "%imgui%\imgui_widgets.cpp" "%imgui%\imgui_demo.cpp" ^
    "%imgui%\backends\imgui_impl_glfw.cpp" "%imgui%\backends\imgui_impl_opengl3.cpp" ^
    || goto build_failed

echo Building the CUDA release executable for GPU target %gpu_arch%...
set "failure=Compiling or linking the CUDA executable failed."
rem Keep split compilation disabled. It can crash in CUDA 13.1 on Windows.
"%nvcc%" --std=c++17 -arch=%gpu_arch% -O3 -Xptxas=-O3 -DNDEBUG -DNOMINMAX -DGLFW_INCLUDE_NONE ^
    -DGLM_CUDA_FORCE_HOST_FUNC ^
    --threads=%CUDA_BUILD_JOBS% --use_fast_math --relocatable-device-code=true ^
    -Xcompiler=/MD,/O2,/EHsc,/utf-8,/Zc:preprocessor,/permissive- -Xlinker=/LTCG,/INCREMENTAL:NO ^
    -I".." -I"..\compute" -I"%debug_dir%" -I"..\compute\fluidkernels" -I"..\compute\memory" ^
    -I"..\compute\spatial" -I"..\compute\particles" -I"..\compute\rendering" -I"..\glad\include" -I"..\glm-1.0.2" ^
    -I"%glfw%\include" -I"%imgui%" -I"%imgui%\backends" ^
    "..\src\main.cu" "..\src\buttons.cu" "..\src\floor_render.cu" "..\src\settings.cu" ^
    "..\src\sky.cu" "..\src\ui.cu" ^
    "..\compute\compute.cu" "..\compute\state.cu" "%debug_dir%\debug.cu" ^
    "..\compute\fluidkernels\kernels.cu" "..\compute\memory\mem.cu" "..\compute\particles\particle.cu" ^
    "..\compute\rendering\render.cu" "..\compute\rendering\cinematic.cu" "..\compute\spatial\spatial.cu" ^
    glad.obj imgui.obj imgui_draw.obj imgui_tables.obj imgui_widgets.obj imgui_demo.obj ^
    imgui_impl_glfw.obj imgui_impl_opengl3.obj "%glfw%\lib-vc2022\glfw3.lib" ^
    opengl32.lib gdi32.lib user32.lib shell32.lib -o fluid_sim_link.exe ^
    || goto build_failed

set "failure=Could not copy the sky shaders into the build directory."
copy /y "..\src\sky.vert" "sky.vert" >nul || goto build_failed
copy /y "..\src\sky.frag" "sky.frag" >nul || goto build_failed
set "failure=Could not write build\fluid_sim.exe. Close it if it is running."
move /y "fluid_sim_link.exe" "fluid_sim.exe" >nul || goto build_failed
echo [OK] "%CD%\fluid_sim.exe"
popd
popd
exit /b 0

:build_failed
popd
:failed
echo [ERROR] %failure% 1>&2
popd
exit /b 1

:invalid_args
echo [ERROR] Unknown build option. 1>&2
call :usage
exit /b 2

:usage
echo Usage: %~nx0 [all]
echo   Default: Optimize for the first detected NVIDIA GPU, with an RTX 2050 fallback.
echo   all:     Build for all GPU architectures supported by this CUDA Toolkit.
echo   Set CUDA_BUILD_JOBS to increase the default 1 CUDA compiler worker.
exit /b 0

