cmake_minimum_required(VERSION 3.24)
project(gemm_portfolio LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 5090 = sm_120 (Blackwell consumer). Requires CUDA Toolkit >= 12.8.
# project(CUDA) pre-populates CMAKE_CUDA_ARCHITECTURES with a compiler
# default before this point, so it's never NOT DEFINED - set unconditionally.
set(CMAKE_CUDA_ARCHITECTURES 120)

add_executable(bench
  harness.cu
  kernels/naive_simt.cu
  kernels/shmem_simt.cu
  kernels/simt_tiled.cu
  kernels/simt_tiled_simple.cu
  kernels/wmma_simple.cu
  kernels/wmma_simple_gpt.cu
  kernels/wmma_simple_gpt_rewrite.cu
  # M1: kernels/simt_tiled.cu
  # M2: kernels/wmma.cu
  # M3: kernels/mma_pipeline.cu
  # M5: kernels/cute.cu
)

target_include_directories(bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(bench PRIVATE cublas cublasLt)
set_target_properties(bench PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
