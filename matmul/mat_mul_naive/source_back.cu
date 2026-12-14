#include <iostream>
#include "source.cuh"

#define BLOCK_SIZE 16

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

	if (col >= N || row >= M) return;
	
	float val = 0.0f;
	for (int k = 0; k < N; ++k) {
		val += A[row * N + k] * B[k * P + col];
	}

	C[row * P + col] = val;

}

void callMatMul() {
	size_t array_size = 10;
	
	float* a_host = nullptr;
	float* b_host = nullptr;
	float* c_host = nullptr;

	a_host = (float*) malloc(array_size * sizeof(float));
	b_host = (float*) malloc(array_size * sizeof(float));

	uint temp_sum = 0;

	for (size_t i = 0; i < array_size; ++i) {
		a_host[i] = i * 2;
		b_host[i] = i * 3;
		temp_sum += a_host[i] + b_host[i];
	}

	std::cout << "CPU sum = " << temp_sum << std::endl;

	float* a_d;
	float* b_d;
	float* c_d;

	CUDA_CHECK(cudaMalloc(&a_d, sizeof(float) * array_size));
	CUDA_CHECK(cudaMalloc(&b_d, sizeof(float) * array_size));

	CUDA_CHECK(cudaMemcpy(a_d, a_host,
						 array_size * sizeof(float),
						 cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(b_d, b_host,
												array_size * sizeof(float),
												cudaMemcpyHostToDevice));

	uint threads_per_block = 16;
  uint blocks_per_grid =
			(array_size + threads_per_block - 1) / threads_per_block;
	size_t shared_mem_bytes = threads_per_block	 * sizeof(float);

	c_host = (float*) malloc(threads_per_block * sizeof(float));	
	CUDA_CHECK(cudaMalloc(&c_d, sizeof(float) * threads_per_block));	

	MatMulKernel<<<blocks_per_grid, threads_per_block, shared_mem_bytes>>>(a_d, b_d, c_d, array_size);

	CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(c_host, c_d,
						 threads_per_block * sizeof(float),
						 cudaMemcpyDeviceToHost));

	uint sum = 0;					 
	for (size_t i = 0; i < threads_per_block; ++i){
		std::cout << c_host[i] << " ";
		sum += c_host[i];
	}

	std::cout << std::endl;

	std::cout << "Sum = " << sum << std::endl;

	free(a_host); free(b_host); free(c_host);
	cudaFree(a_d); cudaFree(b_d); cudaFree(c_d);
}