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

__global__ void kernel(const float* __restrict__ in, float* __restrict__ out) {
  int idx = threadIdx.x + blockDim.x * blockIdx.x;

  __shared__ float shmem[32];

	int tid = threadIdx.x;

	shmem[tid] = in[idx];
	__syncthreads();

	for (int i = 16; i > 0; i >>= 1) {
		if (tid  < i) {
			shmem[tid] += shmem[tid + i];
		}

		__syncthreads();
	}

	if (threadIdx.x == 0) *out = shmem[0];
}

void callKernel() {
	size_t size = 32 * sizeof(float);

	float *a_h = nullptr, *a_d = nullptr;
	float *b_h = nullptr, *b_d = nullptr;

	a_h = (float*)malloc(size);
	b_h = (float*)malloc(1 * sizeof(float));

	for (int i = 0; i < 32; ++i) a_h[i] = i;

	CUDA_CHECK(cudaMalloc(&a_d, size));
	CUDA_CHECK(cudaMalloc(&b_d, 1 * sizeof(float)));
	CUDA_CHECK(cudaMemcpy(a_d, a_h, size, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(b_d, 0, 1 * sizeof(float)));

	kernel<<<1, 32>>>(a_d, b_d);
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(b_h, b_d, 1 * sizeof(float), cudaMemcpyDeviceToHost));

	std::cout << "b = " << *b_h << std::endl;

	cudaFree(a_d);
	cudaFree(b_d);
	free(a_h);
	free(b_h);
}