#include <iostream>
#include "source.cuh"

#define CUDA_CHECK(call) \
	do { \
		cudaError_t err = call; \
		if (err != cudaSuccess) { \
			std::cerr << "Error!\n"; \
			exit(1); \
		} \
	} while(0)

__global__ void addVectors(float* a, float* b, float* c, size_t size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (idx >= size) {
		printf("Oops!!!\n");
		return;
	}

	c[idx] = a[idx] + b[idx];
}

void callAdd() {
	size_t array_size = 3200;
	
	float* a_host = nullptr;
	float* b_host = nullptr;
	float* c_host = nullptr;

	a_host = (float*) malloc(array_size * sizeof(float));
	b_host = (float*) malloc(array_size * sizeof(float));
	c_host = (float*) malloc(array_size * sizeof(float));

	for (size_t i = 0; i < array_size; ++i) {
		a_host[i] = i * 2;
		b_host[i] = i * 3;
	}

	float* a_d;
	float* b_d;
	float* c_d;

	CUDA_CHECK(cudaMalloc(&a_d, sizeof(float) * array_size));
	CUDA_CHECK(cudaMalloc(&b_d, sizeof(float) * array_size));
	CUDA_CHECK(cudaMalloc(&c_d, sizeof(float) * array_size));

	CUDA_CHECK(cudaMemcpy(a_d, a_host,
						 array_size * sizeof(float),
						 cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(b_d, b_host,
												array_size * sizeof(float),
												cudaMemcpyHostToDevice));

	uint threads_per_block = 16;
  uint blocks_per_grid =
			(array_size + threads_per_block - 1) / threads_per_block;

	addVectors<<<blocks_per_grid, threads_per_block>>>(a_d, b_d, c_d, array_size);

	CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(c_host, c_d,
						 array_size * sizeof(float),
						 cudaMemcpyDeviceToHost));

	for (size_t i = 0; i < array_size; ++i){
		std::cout << c_host[i] << " ";
	}

	std::cout << std::endl;

	free(a_host); free(b_host); free(c_host);
	cudaFree(a_d); cudaFree(b_d); cudaFree(c_d);
}