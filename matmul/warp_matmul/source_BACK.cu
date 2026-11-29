#include "source.cuh"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#define BLOCK_SIZE 16

#define CUDA_CHECK(call)       \
	do                           \
	{                            \
		cudaError_t err = call;    \
		if (err != cudaSuccess)    \
		{                          \
			std::cerr << "Error!\n"; \
			exit(1);                 \
		}                          \
	} while (0)

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 16 // tile size for C (16x16)
#endif

// We’ll have each thread compute a 2x2 output tile in registers.
// So we only need (BLOCK_SIZE / 2) x (BLOCK_SIZE / 2) threads per block.
#define THREADS_PER_DIM (BLOCK_SIZE / 2)

// A: M x K
// B: K x N
// C: M x N
#include <cuda_runtime.h>
#include <cstdio>

constexpr int WARP_SIZE = 32;

// Same generic topology as MMVQ:
template<int N>
__host__ __device__ constexpr int get_nwarps() {
    if constexpr (N <= 4) {
        return 4;
    } else if constexpr (N <= 8) {
        return 2;
    } else {
        return 1;
    }
}

template<int N>
__host__ __device__ constexpr int get_rows_per_block() {
    if constexpr (N == 1) {
        return 1;
    } else {
        return 2;
    }
}

// Important: XOR shuffle gives the completed sum to EVERY lane,
// which is how MMVQ can later let lane i write row i.
__device__ __forceinline__
float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset);
    }
    return x;
}


// A: [M, K]
// B: [K, N]
// C: [M, N]
//
// N is intentionally compile-time, like ncols_dst in MMVQ.
template<int N>
__global__ void matmul_mmvq_style(
    const float *__restrict__ A,
    const float *__restrict__ B,
    float       *__restrict__ C,
    int M,
    int K)
{
    constexpr int nwarps = get_nwarps<N>();
    constexpr int rows_per_cuda_block = get_rows_per_block<N>();

    // Exactly the MMVQ-style thread organization:
    //
    // threadIdx.x = lane
    // threadIdx.y = warp
    //
    // blockDim = (32, nwarps)
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int tid = WARP_SIZE * warp + lane;

    // This CUDA block produces rows_per_cuda_block rows of C.
    const int row0 = rows_per_cuda_block * blockIdx.x;

    // Same conceptual layout as MMVQ:
    //
    //     tmp[column][row]
    //
    // Every thread has its OWN private partial sums.
    float tmp[N][rows_per_cuda_block] = {{0.0f}};


    // ============================================================
    // K DIMENSION PARTITION
    // ============================================================
    //
    // MMVQ does something conceptually like:
    //
    //   kbx = function(tid);
    //   kbx += blocks_per_iter;
    //
    // Here there is no quantization, so each thread simply owns
    //
    //   k = tid,
    //       tid + total_threads,
    //       tid + 2*total_threads,
    //       ...
    //
    constexpr int threads_per_block = nwarps * WARP_SIZE;

    for (int k = tid; k < K; k += threads_per_block) {

#pragma unroll
        for (int j = 0; j < N; ++j) {

            // B[k,j] is shared conceptually between the rows
            // this thread is accumulating.
            const float b = B[k * N + j];

#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {

                const int row = row0 + i;

                if (row < M) {
                    const float a = A[row * K + k];

                    // Partial contribution to C[row, j]
                    tmp[j][i] += a * b;
                }
            }
        }
    }


    // ============================================================
    // CROSS-WARP REDUCTION
    // ============================================================
    //
    // Same strange-looking organization as MMVQ:
    //
    // [other warp][column][row][lane]
    //
    // Warp 0 keeps its tmp[][] in registers.
    // Warps 1..nwarps-1 dump their partial sums here.
    //
    __shared__ float tmp_shared[
        (nwarps > 1 ? nwarps - 1 : 1)
    ][N][rows_per_cuda_block][WARP_SIZE];


    if (warp > 0) {
#pragma unroll
        for (int j = 0; j < N; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {

                tmp_shared[warp - 1][j][i][lane] =
                    tmp[j][i];
            }
        }
    }

    __syncthreads();


    // From here on, only warp 0 participates.
    if (warp > 0) {
        return;
    }


    // ============================================================
    // WARP 0:
    //
    //   1. combine corresponding lanes of all warps
    //   2. reduce the 32 lanes
    //   3. write C
    // ============================================================

#pragma unroll
    for (int j = 0; j < N; ++j) {

#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {

            // --------------------------------------
            // Step 1:
            // same-lane reduction ACROSS warps
            // --------------------------------------

#pragma unroll
            for (int w = 0; w < nwarps - 1; ++w) {
                tmp[j][i] +=
                    tmp_shared[w][j][i][lane];
            }


            // --------------------------------------
            // Step 2:
            // reduction ACROSS lanes
            // --------------------------------------

            tmp[j][i] = warp_reduce_sum(tmp[j][i]);


            // --------------------------------------
            // Step 3:
            // write output
            //
            // XOR reduction leaves the sum in EVERY
            // lane. So lane i can write row i.
            // --------------------------------------

            const int row = row0 + i;

            if (lane == i && row < M) {
                C[row * N + j] = tmp[j][i];
            }
        }
    }
}

template<int N>
void launch_matmul(
    const float *A,
    const float *B,
    float *C,
    int M,
    int K,
    cudaStream_t stream = 0)
{
    constexpr int nwarps = get_nwarps<N>();
    constexpr int rows_per_block = get_rows_per_block<N>();

    dim3 block(
        WARP_SIZE,   // threadIdx.x = lane
        nwarps       // threadIdx.y = warp
    );

    dim3 grid(
        (M + rows_per_block - 1) / rows_per_block
    );

    matmul_mmvq_style<N>
        <<<grid, block, 0, stream>>>(A, B, C, M, K);
}

// Simple CPU reference GEMM: C = A * B
void gemm_cpu(const std::vector<float> &A,
							const std::vector<float> &B,
							std::vector<float> &C,
							int M, int N, int K)
{
	for (int i = 0; i < M; ++i)
	{
		for (int j = 0; j < N; ++j)
		{
			float acc = 0.0f;
			for (int k = 0; k < K; ++k)
			{
				acc += A[i * K + k] * B[k * N + j];
			}
			C[i * N + j] = acc;
		}
	}
}

__global__ void MatMulKernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M, int N, int P)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= P) {
        return;
    }

    float acc = 0.0f;
    for (int k = 0; k < N; ++k) {
        acc += A[row * N + k] * B[k * P + col];
    }
    C[row * P + col] = acc;
}

void callMatMul()
{
    constexpr int M = 64;
    constexpr int K = 64;
    constexpr int N = 4;

    std::cout << "Running tiled warp GEMM with M=" << M
              << ", K=" << K << ", N=" << N << std::endl;

    std::vector<float> h_A(static_cast<size_t>(M) * K);
    std::vector<float> h_B(static_cast<size_t>(K) * N);
    std::vector<float> h_C(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> h_C_ref(static_cast<size_t>(M) * N, 0.0f);

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float &v : h_A) v = dist(rng);
    for (float &v : h_B) v = dist(rng);

    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_C = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, h_B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, h_C.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, h_C.size() * sizeof(float)));

    launch_matmul<N>(d_A, d_B, d_C, M, K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));

    gemm_cpu(h_A, h_B, h_C_ref, M, N, K);

    double max_abs_diff = 0.0;
    bool all_ok = true;

    for (size_t i = 0; i < h_C.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(h_C_ref[i]) - static_cast<double>(h_C[i]));
        max_abs_diff = std::max(max_abs_diff, diff);
        if (diff > 1e-3) {
            all_ok = false;
        }
    }

    if (all_ok) {
        std::cout << "Validation PASSED. Max abs diff = " << max_abs_diff << std::endl;
    } else {
        std::cout << "Validation FAILED. Max abs diff = " << max_abs_diff << std::endl;
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
}