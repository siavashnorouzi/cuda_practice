#include <iostream>
#include "source.cuh"

#define TILE_WIDTH 16

#define CUDA_CHECK(call) \
	do { \
		cudaError_t err = call; \
		if (err != cudaSuccess) { \
			std::cerr << "Error!\n"; \
			exit(1); \
		} \
	} while(0)

__global__ void MatMulKernel(float* A, float* B, float* C, int M, int N, int P) {
  // A: M x N
	// B: N x P
	// C: M x P 
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	int row = blockIdx.y * blockDim.y + threadIdx.y;

	if (col >= P || row >= M) return;

	__shared__ float tileA[TILE_WIDTH][TILE_WIDTH];
	__shared__ float tileB[TILE_WIDTH][TILE_WIDTH];
	
	float val = 0.0f;

	int tx = threadIdx.x;
	int ty = threadIdx.y;

	for (int k = 0; k < (N + TILE_WIDTH - 1) / TILE_WIDTH; ++k) {
		int tiledCol = k * TILE_WIDTH + tx;
		int tiledRow = k * TILE_WIDTH + ty;

		if (row < M && tiledCol < N) {
			tileA[ty][tx] = A[row * N + tiledCol];
			
		} else {
			tileA[ty][tx] = 0.0f;
		}

		if (tiledRow < N && col < P) {
			tileB[ty][tx] = B[tiledRow * P + col];
		} else {
			tileB[ty][tx] = 0.0f;
		}
		__syncthreads();

		for (int m = 0; m < TILE_WIDTH; ++m) {
			val += tileA[ty][m] * tileB[m][tx];
		}

		__syncthreads();
	}

	C[row * P + col] = val;
}

void callMatMul() {
	uint M = 4, N = 4, P = 4;

	size_t sizeA = M * N * sizeof(float);
	size_t sizeB = N * P * sizeof(float);
	size_t sizeC = M * P * sizeof(float);
	
	float* a_host = (float*)malloc(sizeA);
	float* b_host = (float*)malloc(sizeB);
	float* c_host = (float*)malloc(sizeC);

	for (int i = 0; i < M * N; ++i) a_host[i] = i + 1;
	for (int i = 0; i < N * P; ++i) b_host[i] = i + 1;

	float* a_d;
	float* b_d;
	float* c_d;

	CUDA_CHECK(cudaMalloc(&a_d, sizeA));
	CUDA_CHECK(cudaMalloc(&b_d, sizeB));

	CUDA_CHECK(cudaMemcpy(a_d, a_host,
						 sizeA,
						 cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(b_d, b_host,
												sizeB,
												cudaMemcpyHostToDevice));

	dim3 block_dim = {TILE_WIDTH, TILE_WIDTH};
  dim3 grid_dim = {(P + TILE_WIDTH - 1) / TILE_WIDTH, (M + TILE_WIDTH - 1) / TILE_WIDTH};
	//size_t shared_mem_bytes = threads_per_block	 * sizeof(float);

	CUDA_CHECK(cudaMalloc(&c_d, sizeC));	

	MatMulKernel<<<grid_dim, block_dim>>>(a_d, b_d, c_d, M, N, P);

	CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(c_host, c_d,
						 sizeC,
						 cudaMemcpyDeviceToHost));

	uint sum = 0;					 
	for (int i = 0; i < M; ++i) {
		for (int j = 0; j < P; ++j) {
			std::cout << c_host[i * P + j] << " ";
		}
		std::cout << "\n";
	}

	free(a_host); free(b_host); free(c_host);
	cudaFree(a_d); cudaFree(b_d); cudaFree(c_d);
}