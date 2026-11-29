cmake_minimum_required(VERSION 3.23)
project(test LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED TRUE)

# -------------------------
# Architecture flags (IMPORTANT)
# cp.async requires sm_80+
# -------------------------
set(CMAKE_CUDA_ARCHITECTURES "80;86;87")

# If you ONLY want Jetson Orin:
# set(CMAKE_CUDA_ARCHITECTURES "87")

# If you ONLY want Ampere desktop GPUs:
# set(CMAKE_CUDA_ARCHITECTURES "80;86")

# -------------------------
# Enable optimizations
# -------------------------
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")

# Allow larger shared memory allocations (for async GEMM)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas=-v -maxrregcount=255")

# Enable separable compilation (useful for CUDA)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# -------------------------
# Find CUDA runtime
# -------------------------
find_package(CUDAToolkit REQUIRED)

# -------------------------
# Executable + includes
# -------------------------
add_executable(${PROJECT_NAME}
    main.cpp
    source.cu        # your async gemm file
)

target_include_directories(${PROJECT_NAME}
    PRIVATE
        ${CMAKE_SOURCE_DIR}
)

# -------------------------
# Link CUDA runtime
# -------------------------
target_link_libraries(${PROJECT_NAME}
    PRIVATE
        CUDA::cudart
)
