#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <functional>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Conventions (every kernel in this project obeys these, no exceptions):
//
//   All matrices are ROW-MAJOR, half (FP16) storage, FP32 accumulation.
//     A : M x K   (lda = K)
//     B : K x N   (ldb = N)
//     C : M x N   (ldc = N)
//
//   Computes:  C = alpha * (A @ B) + beta * C
//
//   A kernel's launch wrapper MUST be asynchronous: enqueue work on `stream`
//   and return immediately. No cudaDeviceSynchronize, no implicit sync.
//   The harness owns all timing and synchronization.
//
//   M1 (SIMT), M2 (WMMA), M3 (mma.sync + cp.async + swizzle), M5 (CuTe) all
//   implement exactly this signature and self-register. M0's job is to make
//   the number ("% of cuBLAS on sm_120") trustworthy and identical across all
//   of them.
// ---------------------------------------------------------------------------

using GemmLaunch = std::function<void(const half* A, const half* B, half* C,
                                      int M, int N, int K,
                                      float alpha, float beta,
                                      cudaStream_t stream)>;

struct GemmKernel {
    std::string name;
    GemmLaunch  run;
};

// Meyers-singleton registry. The function-local static dodges static-init-order
// issues, so kernels living in separate .cu files can self-register safely.
std::vector<GemmKernel>& kernel_registry();

// Returns true so it can be used in a file-scope static initializer:
//   static const bool _reg = register_kernel({"my_kernel", my_launch});
bool register_kernel(GemmKernel k);

struct GemmProblem {
    int M, N, K;
    std::string tag;
};

// Fixed, forever-stable sweep. M1..M5 are all measured on exactly these
// shapes so the numbers are comparable across milestones and across time.
std::vector<GemmProblem> default_problem_set();
