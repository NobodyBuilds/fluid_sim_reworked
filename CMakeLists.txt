cmake_minimum_required(VERSION 3.24)

# Keep the original first-GPU default and allow -DCMAKE_CUDA_ARCHITECTURES=all.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
                    OUTPUT_VARIABLE capability ERROR_QUIET)
    if(capability MATCHES "^([0-9]+)\\.([0-9]+)")
        set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
    else()
        set(CMAKE_CUDA_ARCHITECTURES 86)
    endif()
endif()
project(fluid_sim LANGUAGES C CXX CUDA)

# nvcc can split NMake's absolute /Fd path at spaces during the device link.
if(CMAKE_GENERATOR STREQUAL "NMake Makefiles" AND CMAKE_CURRENT_BINARY_DIR MATCHES " ")
    string(REPLACE "-Fd<TARGET_COMPILE_PDB>" "-Fdfluid_sim_device.pdb"
           CMAKE_CUDA_DEVICE_LINK_EXECUTABLE "${CMAKE_CUDA_DEVICE_LINK_EXECUTABLE}")
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(FetchContent)
set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/imgui-1.91.1" CACHE PATH "ImGui headers and backends")
if(NOT EXISTS "${IMGUI_DIR}/imgui.h" OR NOT EXISTS "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp")
    FetchContent_Declare(imgui_headers URL https://github.com/ocornut/imgui/archive/refs/tags/v1.91.1.tar.gz)
    FetchContent_MakeAvailable(imgui_headers)
    set(IMGUI_DIR "${imgui_headers_SOURCE_DIR}")
endif()

find_package(OpenGL REQUIRED)
find_path(GLM_DIR glm/glm.hpp HINTS "${CMAKE_CURRENT_SOURCE_DIR}/glm-1.0.2")
if(NOT GLM_DIR)
    FetchContent_Declare(glm_headers URL https://github.com/g-truc/glm/archive/refs/tags/1.0.2.tar.gz
                         SOURCE_SUBDIR skip_cmake)
    FetchContent_MakeAvailable(glm_headers)
    set(GLM_DIR "${glm_headers_SOURCE_DIR}")
endif()
if(WIN32)
    set(GLFW_DIR "${CMAKE_CURRENT_SOURCE_DIR}/glfw-3.4.bin.WIN64" CACHE PATH "GLFW binary package")
    if(NOT EXISTS "${GLFW_DIR}/lib-vc2022/glfw3.lib")
        FetchContent_Declare(glfw_win URL https://github.com/glfw/glfw/releases/download/3.4/glfw-3.4.bin.WIN64.zip)
        FetchContent_MakeAvailable(glfw_win)
        set(GLFW_DIR "${glfw_win_SOURCE_DIR}")
    endif()
    set(glfw_libs "${GLFW_DIR}/lib-vc2022/glfw3.lib" gdi32 user32 shell32)
else()
    find_package(glfw3 3.3 CONFIG REQUIRED)
    set(glfw_libs glfw)
endif()

set(GLAD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/glad" CACHE PATH "Generated GLAD loader")
# GLAD 1 is required for glad/glad.h and gladLoadGLLoader.
if(NOT EXISTS "${GLAD_DIR}/src/glad.c" OR NOT EXISTS "${GLAD_DIR}/include/glad/glad.h"
   OR NOT EXISTS "${GLAD_DIR}/include/KHR/khrplatform.h")
    set(GLAD_DIR "${CMAKE_CURRENT_BINARY_DIR}/_deps/glad")
    if(NOT EXISTS "${GLAD_DIR}/src/glad.c" OR NOT EXISTS "${GLAD_DIR}/include/glad/glad.h"
       OR NOT EXISTS "${GLAD_DIR}/include/KHR/khrplatform.h")
        include(FetchContent)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        FetchContent_Declare(glad_generator
            URL https://github.com/Dav1dde/glad/archive/refs/tags/v0.1.36.tar.gz
            SOURCE_SUBDIR skip_cmake)
        FetchContent_MakeAvailable(glad_generator)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -m glad --profile core --api gl=4.6
                        --generator c --spec gl --reproducible --out-path "${GLAD_DIR}"
                        WORKING_DIRECTORY "${glad_generator_SOURCE_DIR}" COMMAND_ERROR_IS_FATAL ANY)
    endif()
endif()

add_executable(fluid_sim
    src/main.cu
    src/buttons.cu
    src/floor_render.cu
    src/settings.cu
    src/sky.cu
    src/ui.cu
    compute/compute.cu
    compute/state.cu
    compute/debug/debug.cu
    compute/fluidkernels/kernels.cu
    compute/memory/mem.cu
    compute/particles/particle.cu
    compute/rendering/render.cu
    compute/spatial/spatial.cu
    "${GLAD_DIR}/src/glad.c"
    imgui/imgui.cpp
    imgui/imgui_draw.cpp
    imgui/imgui_tables.cpp
    imgui/imgui_widgets.cpp
    imgui/imgui_demo.cpp
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
)
set_target_properties(fluid_sim PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>"
)
target_compile_features(fluid_sim PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(fluid_sim PRIVATE
    . compute compute/debug compute/fluidkernels compute/memory
    compute/particles compute/rendering
    "${GLAD_DIR}/include" "${GLM_DIR}"
    "${IMGUI_DIR}" "${IMGUI_DIR}/backends"
)
target_compile_definitions(fluid_sim PRIVATE NOMINMAX GLFW_INCLUDE_NONE
    "$<$<COMPILE_LANGUAGE:CUDA>:GLM_CUDA_FORCE_HOST_FUNC>"
)

if(NOT DEFINED ENV{CUDA_BUILD_JOBS})
    set(CUDA_BUILD_JOBS 1 CACHE STRING "nvcc workers per source")
else()
    set(CUDA_BUILD_JOBS "$ENV{CUDA_BUILD_JOBS}" CACHE STRING "nvcc workers per source")
endif()
# Avoid --split-compile with CUDA 13.1 on Windows.
target_compile_options(fluid_sim PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--threads=${CUDA_BUILD_JOBS};--use_fast_math>"
    "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3;-Xptxas=-O3>"
)
if(WIN32)
    target_include_directories(fluid_sim PRIVATE "${GLFW_DIR}/include")
endif()
if(MSVC)
    target_compile_options(fluid_sim PRIVATE
        "$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>"
        "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CONFIG:Release>>:/GL>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:preprocessor,/permissive->"
    )
    target_link_options(fluid_sim PRIVATE "$<HOST_LINK:$<$<CONFIG:Release>:/LTCG;/INCREMENTAL:NO>>")
endif()
target_link_libraries(fluid_sim PRIVATE ${glfw_libs} OpenGL::GL ${CMAKE_DL_LIBS})

foreach(shader IN ITEMS sky.vert sky.frag)
    configure_file("src/${shader}" "${shader}" COPYONLY)
endforeach()
