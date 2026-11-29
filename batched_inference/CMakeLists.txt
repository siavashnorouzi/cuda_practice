cmake_minimum_required(VERSION 3.10)
project(TensorRTInference)

set(CMAKE_CXX_STANDARD 14)

find_package(CUDAToolkit REQUIRED)

# Set TensorRT_DIR to wherever your TensorRT headers and libs are
include_directories(/usr/include/x86_64-linux-gnu)  # Update if different
include_directories(/usr/include)
include_directories(/home/siavash/TensorRT-10.12.0.36/include)
include_directories(/usr/local/cuda-12.8/targets/x86_64-linux/include)
link_directories(/usr/lib/x86_64-linux-gnu)         # Update if different

add_executable(trt_runner main.cpp)

target_link_libraries(trt_runner
    nvinfer
    nvonnxparser
    cudart
)
