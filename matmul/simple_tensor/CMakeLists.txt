cmake_minimum_required(VERSION 3.24)
project(simple_tensor LANGUAGES CXX CUDA)

# Compile for the GPU installed on this machine. Override with
# -DCMAKE_CUDA_ARCHITECTURES=80, for example, when building elsewhere.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
add_executable(simple_tensor source.cu)
set_target_properties(simple_tensor PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON)
