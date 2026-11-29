cmake_minimum_required(VERSION 3.18)

# Default to Orin (sm_87); override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 87)
endif()

# Find nvcc even if it isn't on PATH.
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda/bin/nvcc)
    set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()

project(nchw_nhwc_cuda LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(nchw_nhwc main.cu)
target_compile_options(nchw_nhwc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

enable_testing()
add_test(NAME small  COMMAND nchw_nhwc 2 3 4 5)
add_test(NAME odd    COMMAND nchw_nhwc 1 7 13 17)
add_test(NAME resnet COMMAND nchw_nhwc 8 64 56 56)
