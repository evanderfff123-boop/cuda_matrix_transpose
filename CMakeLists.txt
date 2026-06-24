cmake_minimum_required(VERSION 3.18)
project(cuda_matrix_transpose LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(GPU_ARCH "75" CACHE STRING
    "CUDA architecture to build for, for example 75, 80, or 86")
set(CMAKE_CUDA_ARCHITECTURES "${GPU_ARCH}")

option(BUILD_BENCHMARK "Build the benchmark executable" ON)
option(BUILD_TESTS "Build correctness tests" ON)

find_package(CUDAToolkit REQUIRED)

add_subdirectory(src)

if(BUILD_BENCHMARK)
    add_subdirectory(benchmark)
endif()

if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
