cmake_minimum_required(VERSION 3.25)
project(black_hole LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "The black hole simulator uses Win32 and must be built for Windows.")
endif()

option(BLACK_HOLE_CUDA "Calculate camera frames on a CUDA-capable GPU" ON)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

add_executable(black_hole WIN32 black_hole.cpp)
target_compile_features(black_hole PRIVATE cxx_std_20)
target_compile_definitions(black_hole PRIVATE UNICODE _UNICODE)
target_link_libraries(black_hole PRIVATE comctl32 gdi32 user32 opengl32)
set_target_properties(black_hole PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(black_hole PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
elseif(MINGW)
    target_link_options(black_hole PRIVATE -municode)
endif()

if(BLACK_HOLE_CUDA)
    set(CMAKE_CUDA_ARCHITECTURES "75-real;75-virtual;86-real;89-real" CACHE STRING
        "CUDA GPU architectures")
    enable_language(CUDA)
    target_sources(black_hole PRIVATE lens_cuda.cu mhd.cu)
    target_compile_definitions(black_hole PRIVATE BLACK_HOLE_CUDA)
    set_target_properties(black_hole PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED YES
        CUDA_EXTENSIONS OFF
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_RUNTIME_LIBRARY Static)
    if(MSVC)
        target_compile_options(black_hole PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc>)
    endif()
endif()
