#include "gemm_harness.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace
{

    constexpr static int kBlockSize = 32;

    __global__ void shmem_kernel(const half *__restrict__ A,
                                 const half *__restrict__ B,
                                 half *__restrict__ C,
                                 int M, int N, int K,
                                 float alpha, float beta)
    {
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (row >= M || col >= N)
            return;

        __shared__ float As[kBlockSize][kBlockSize + 1];
        __shared__ float Bs[kBlockSize][kBlockSize + 1];

        float acc = 0.0f;

        for (int k = 0; k < K; k += kBlockSize)
        {
            int tx = threadIdx.x;
            int ty = threadIdx.y;

            As[ty][tx] = __half2float(A[(size_t)row * K + (k + tx)]);
            Bs[ty][tx] = __half2float(B[(size_t)(k + ty) * N + col]);
            __syncthreads();

            for (int i = 0; i < kBlockSize; ++i)
            {
                acc += As[ty][i] * Bs[i][tx];
            }
            __syncthreads();
        }
        float old = (beta != 0.f) ? __half2float(C[(size_t)row * N + col]) : 0.f;
        C[(size_t)row * N + col] = __float2half(alpha * acc + beta * old);
    }

    void launch(const half *A, const half *B, half *C,
                int M, int N, int K, float alpha, float beta,
                cudaStream_t stream)
    {
        dim3 block(kBlockSize, kBlockSize);
        dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
        shmem_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K, alpha, beta);
    }

    const bool _registered = register_kernel({"shmem_simt", launch});
};