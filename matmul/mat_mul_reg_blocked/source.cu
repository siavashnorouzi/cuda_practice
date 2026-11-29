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
__global__ void gemm_register_blocked(const float *__restrict__ A,
																			const float *__restrict__ B,
																			float *__restrict__ C,
																			int M, int N, int K)
{
	// Block's top-left corner in C
	int blockRow = blockIdx.y * BLOCK_SIZE;
	int blockCol = blockIdx.x * BLOCK_SIZE;

	// Thread indices inside the (THREADS_PER_DIM x THREADS_PER_DIM) block
	int ty = threadIdx.y;
	int tx = threadIdx.x;

	// Each thread computes a 2x2 patch of C:
	// rows: (row0, row1), cols: (col0, col1)
	int row0 = blockRow + 2 * ty;
	int row1 = row0 + 1;
	int col0 = blockCol + 2 * tx;
	int col1 = col0 + 1;

	// Accumulators in registers
	float c00 = 0.0f; // C[row0, col0]
	float c01 = 0.0f; // C[row0, col1]
	float c10 = 0.0f; // C[row1, col0]
	float c11 = 0.0f; // C[row1, col1]

	// Shared memory tiles for A and B
	__shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
	__shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

	int numTiles = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;

	// Flattened thread id within block for cooperative loading
	int tid = ty * blockDim.x + tx;
	int numThreads = blockDim.x * blockDim.y;
	int tileSize = BLOCK_SIZE * BLOCK_SIZE;

	for (int t = 0; t < numTiles; ++t)
	{
		int tileKStart = t * BLOCK_SIZE;

		// Cooperative load of As and Bs tiles into shared memory.
		// Each thread loads multiple elements in a strided fashion.
		for (int idx = tid; idx < tileSize; idx += numThreads)
		{
			int aTileRow = idx / BLOCK_SIZE;
			int aTileCol = idx % BLOCK_SIZE;

			int globalARow = blockRow + aTileRow;
			int globalACol = tileKStart + aTileCol;

			if (globalARow < M && globalACol < K)
			{
				As[aTileRow][aTileCol] = A[globalARow * K + globalACol];
			}
			else
			{
				As[aTileRow][aTileCol] = 0.0f;
			}

			int bTileRow = idx / BLOCK_SIZE;
			int bTileCol = idx % BLOCK_SIZE;

			int globalBRow = tileKStart + bTileRow;
			int globalBCol = blockCol + bTileCol;

			if (globalBRow < K && globalBCol < N)
			{
				Bs[bTileRow][bTileCol] = B[globalBRow * N + globalBCol];
			}
			else
			{
				Bs[bTileRow][bTileCol] = 0.0f;
			}
		}

		__syncthreads();

		// Now do the register-blocked multiply-accumulate for this tile.
		// Our 2x2 patch indices inside the tile:
		// we only compute if indices are within matrix bounds
		bool row0_valid = (row0 < M);
		bool row1_valid = (row1 < M);
		bool col0_valid = (col0 < N);
		bool col1_valid = (col1 < N);

		int tileRow0 = row0 - blockRow; // in [0, BLOCK_SIZE)
		int tileRow1 = tileRow0 + 1;
		int tileCol0 = col0 - blockCol;
		int tileCol1 = tileCol0 + 1;

		// Only compute if at least some outputs are in-bounds
		if ((row0_valid || row1_valid) && (col0_valid || col1_valid))
		{
#pragma unroll
			for (int k = 0; k < BLOCK_SIZE; ++k)
			{
				float a0 = 0.0f;
				float a1 = 0.0f;
				float b0 = 0.0f;
				float b1 = 0.0f;

				if (row0_valid)
				{
					a0 = As[tileRow0][k];
				}
				if (row1_valid && tileRow1 < BLOCK_SIZE)
				{
					a1 = As[tileRow1][k];
				}
				if (col0_valid)
				{
					b0 = Bs[k][tileCol0];
				}
				if (col1_valid && tileCol1 < BLOCK_SIZE)
				{
					b1 = Bs[k][tileCol1];
				}

				// 2x2 outer product:
				// [c00 c01; c10 c11] += [a0; a1] * [b0 b1]
				c00 += a0 * b0;
				c01 += a0 * b1;
				c10 += a1 * b0;
				c11 += a1 * b1;
			}
		}

		__syncthreads();
	}

	// Write results back to C if within bounds
	if (row0 < M && col0 < N)
	{
		C[row0 * N + col0] = c00;
	}
	if (row0 < M && col1 < N)
	{
		C[row0 * N + col1] = c01;
	}
	if (row1 < M && col0 < N)
	{
		C[row1 * N + col0] = c10;
	}
	if (row1 < M && col1 < N)
	{
		C[row1 * N + col1] = c11;
	}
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

void callMatMul()
{
	// Matrix dimensions
	int M = 256;
	int N = 256;
	int K = 256;

	std::cout << "Running GEMM with M=" << M
						<< ", N=" << N << ", K=" << K << std::endl;

	// Host memory
	std::vector<float> h_A(M * K);
	std::vector<float> h_B(K * N);
	std::vector<float> h_C(M * N, 0.0f);
	std::vector<float> h_C_ref(M * N, 0.0f);

	// Initialize A and B with random values
	std::mt19937 rng(42);
	std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

	for (int i = 0; i < M * K; ++i)
	{
		h_A[i] = dist(rng);
	}
	for (int i = 0; i < K * N; ++i)
	{
		h_B[i] = dist(rng);
	}

	// Device memory
	float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
	CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(float)));
	CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(float)));
	CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(float)));

	CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(d_C, 0, M * N * sizeof(float)));

	dim3 block(THREADS_PER_DIM, THREADS_PER_DIM);
	dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
						(M + BLOCK_SIZE - 1) / BLOCK_SIZE);

	std::cout << "Launching kernel with block=(" << block.x << ", " << block.y
						<< "), grid=(" << grid.x << ", " << grid.y << ")" << std::endl;

	gemm_register_blocked<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
	CUDA_CHECK(cudaGetLastError());
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));

	// CPU reference
	std::cout << "Computing CPU reference..." << std::endl;
	gemm_cpu(h_A, h_B, h_C_ref, M, N, K);

	// Compare
	double max_abs_err = 0.0;
	double max_rel_err = 0.0;

	for (int i = 0; i < M * N; ++i)
	{
		double ref = h_C_ref[i];
		double val = h_C[i];
		double abs_err = std::fabs(ref - val);
		double rel_err = abs_err / (std::fabs(ref) + 1e-6);

		if (abs_err > max_abs_err)
			max_abs_err = abs_err;
		if (rel_err > max_rel_err)
			max_rel_err = rel_err;
	}

	std::cout << "Max abs error: " << max_abs_err << std::endl;
	std::cout << "Max rel error: " << max_rel_err << std::endl;

	// Cleanup
	CUDA_CHECK(cudaFree(d_A));
	CUDA_CHECK(cudaFree(d_B));
	CUDA_CHECK(cudaFree(d_C));
}