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

__global__ void kernel(float* out) {
  __shared__ float shmem[256];
	int tid = threadIdx.x;
	shmem[tid] = tid;
	__syncthreads();
	out[tid] = shmem[tid * 8];
}

void callKernel() {
	size_t size = 32 * sizeof(float);

	float* a_h = nullptr;
	float* a_d = nullptr;

	a_h = (float*)malloc(size);
	CUDA_CHECK(cudaMalloc(&a_d, size));

	kernel<<<1, 32>>>(a_d);
	CUDA_CHECK(cudaDeviceSynchronize());

	cudaFree(a_d);
	free(a_h);
}