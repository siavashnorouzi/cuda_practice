#include "gemm_harness.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Placeholder candidate kernel. It exists only to exercise the harness seam:
// it self-registers, gets verified against cuBLAS, and gets timed. It is
// deliberately naive (one thread per C element, global-memory inner loop) so
// you should expect a PASS on correctness and a tiny single-digit % of cuBLAS.
//
// This is effectively your M1 starting point. Replace / extend it; everything
// downstream (M2 WMMA, M3 mma.sync, M5 CuTe) is just another file like this.

namespace {

__global__ void naive_kernel(const half* __restrict__ A,
                             const half* __restrict__ B,
                             half* __restrict__ C,
                             int M, int N, int K,
                             float alpha, float beta) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float acc = 0.f;
    for (int k = 0; k < K; ++k)
        acc += __half2float(A[(size_t)row * K + k]) *
               __half2float(B[(size_t)k * N + col]);

    float old = (beta != 0.f) ? __half2float(C[(size_t)row * N + col]) : 0.f;
    C[(size_t)row * N + col] = __float2half(alpha * acc + beta * old);
}

void launch(const half* A, const half* B, half* C,
            int M, int N, int K, float alpha, float beta,
            cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K, alpha, beta);
}

const bool _registered = register_kernel({"naive_simt", launch});

} // namespace
