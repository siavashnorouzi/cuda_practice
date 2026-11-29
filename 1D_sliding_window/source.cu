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

__global__ void kernel(float* in, float* out,
											 size_t size, size_t window_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
	int radius = window_size / 2;

	if (idx >= (size - radius) || idx < radius) return;

	float acc = 0.0;

	for (int i = -radius; i <= radius; ++i) {
		acc += in[idx + i];
	}

	out[idx] = acc;
}

__global__ void kernel_shared(float* in, float* out,
											 size_t size, size_t window_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
	int radius = window_size / 2;

	//if (idx >= (size - radius) || idx < radius) return;

	extern __shared__ float shmem[];

	int t = threadIdx.x;
	int blockStart = blockIdx.x * blockDim.x;
	int tileStart = blockStart - radius;
	int tileSize = blockDim.x + 2 * radius;

	for (int k = t; k < tileSize; k += blockDim.x) {
		int gidx = k + tileStart;

		if (gidx >= 0 && gidx < size) {
			shmem[k] = in[gidx];
		} else {
			shmem[k] = 0.0f;
		}
	}

	__syncthreads();

	if (idx >= radius && idx < size - radius) {
    int local = idx - tileStart;           // center in the tile
    float acc = 0.0f;
    #pragma unroll
    for (int i = -radius; i <= radius; ++i) {
      acc += shmem[local + i];
    }
    out[idx] = acc;
  }

}

void callKernel() {
	size_t array_size = 10;
	
	float* a_host = nullptr;
	float* b_host = nullptr;

	a_host = (float*) malloc(array_size * sizeof(float));
	b_host = (float*) malloc(array_size * sizeof(float));

	for (size_t i = 0; i < array_size; ++i) {
		a_host[i] = i * 2;
	}

	memset(b_host, 0, array_size * sizeof(float));

	float* a_d;
	float* b_d;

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

	int window_size = 5;
	int radius = window_size / 2;

	int shmem_size = (threads_per_block + 2 * radius) * sizeof(float);

	// kernel<<<blocks_per_grid, threads_per_block>>>
	// 													(a_d, b_d, array_size, window_size);

	kernel_shared<<<blocks_per_grid, threads_per_block, shmem_size>>>
														(a_d, b_d, array_size, window_size);

	CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(b_host, b_d,
						 array_size * sizeof(float),
						 cudaMemcpyDeviceToHost));

	for (size_t i = 0; i < array_size; ++i){
		std::cout << b_host[i] << " ";
	}

	std::cout << std::endl;

	free(a_host); free(b_host);
	cudaFree(a_d); cudaFree(b_d);
}