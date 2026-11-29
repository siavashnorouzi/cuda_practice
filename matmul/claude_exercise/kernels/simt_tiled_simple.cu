#include "gemm_harness.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>

namespace
{

    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 16;
    constexpr int TM = 8;
    constexpr int TN = 8;
    constexpr int THREADS = (BM / TM) * (BN / TN); // 256

    static_assert(THREADS == 256, "load mapping below assumes 256 threads");
    static_assert((BM * BK) / 8 == THREADS, "one 8-half vector of A per thread");
    static_assert((BK * BN) / 8 == THREADS, "one 8-half vector of B per thread");

    __global__ void gemm_s2(int M, int N, int K,
                            const __half *A, const __half *B, __half *C)
    {
        __shared__ __half As[BM][BK]; // natural layout (still scalar)
        __shared__ __half Bs[BK][BN];

        // COMPUTE mapping: which 8x8 output micro-tile this thread owns.
        const int threadCol = threadIdx.x % (BN / TN); // [0,16)
        const int threadRow = threadIdx.x / (BN / TN); // [0,16)

        const int rowBase = blockIdx.y * BM;
        const int colBase = blockIdx.x * BN;

        float acc[TM][TN] = {}; // 64 accumulators in registers

        for (int k0 = 0; k0 < K; k0 += BK)
        {
            // LOAD mapping: 256 threads split 2048 halves -> 8 each. Note this has
            // NOTHING to do with threadRow/threadCol above.
            for (int i = threadIdx.x; i < BM * BK; i += 256)
            {
                int r = i / BK, c = i % BK;
                As[r][c] = A[(rowBase + r) * K + k0 + c];
            }
            for (int i = threadIdx.x; i < BK * BN; i += 256)
            {
                int r = i / BN, c = i % BN;
                Bs[r][c] = B[(k0 + r) * N + colBase + c];
            }
            __syncthreads();

            for (int k = 0; k < BK; ++k)
            {
                float regA[TM], regB[TN];
                for (int i = 0; i < TM; ++i)
                    regA[i] = __half2float(As[threadRow * TM + i][k]); // <-- COLUMN read: strided!
                for (int j = 0; j < TN; ++j)
                    regB[j] = __half2float(Bs[k][threadCol * TN + j]); // row read: contiguous

                for (int i = 0; i < TM; ++i) // rank-1 outer product into registers
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] += regA[i] * regB[j];
            }
            __syncthreads();
        }

        for (int i = 0; i < TM; ++i)
            for (int j = 0; j < TN; ++j)
            {
                int r = rowBase + threadRow * TM + i;
                int c = colBase + threadCol * TN + j;
                C[r * N + c] = __float2half(acc[i][j]);
            }
    }

    void launch(const half *A, const half *B, half *C,
                int M, int N, int K, float alpha, float beta,
                cudaStream_t stream)
    {
        assert(M % BM == 0 && N % BN == 0 && K % BK == 0);
        assert(K % 8 == 0 && N % 8 == 0);
        assert((reinterpret_cast<uintptr_t>(A) & 0xF) == 0);
        assert((reinterpret_cast<uintptr_t>(B) & 0xF) == 0);
        assert((reinterpret_cast<uintptr_t>(C) & 0xF) == 0);

        dim3 grid(N / BN, M / BM);
        // gemm_s2<<<grid, THREADS, 0, stream>>>(M, N, K, alpha, A, B, beta, C);
        gemm_s2<<<grid, THREADS, 0, stream>>>(M, N, K, A, B, C);
    }

    const bool _registered = register_kernel({"simt_tiled_simple", launch});

};