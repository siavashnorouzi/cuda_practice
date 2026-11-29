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

__inline__ __device__ float warp_reduction(float val) {
	for (int offset = 16; offset > 0; offset >>= 1) {
		val += __shfl_down_sync(0xffffffff, val, offset);
	}

	return val;
}

__global__ void kernel(const float* __restrict__ in, float* __restrict__ out) {
  int idx = threadIdx.x + blockDim.x * blockIdx.x;

  __shared__ float shmem[32];

	int tid = threadIdx.x;

	float val = warp_reduction(in[idx]);

	if ((tid & 31) == 0) {
		shmem[tid >> 5] = val;
	}
	__syncthreads();

	float final_out = 0.0;

	if (tid < blockDim.x / 32) {
		final_out = warp_reduction(shmem[tid]);
		printf("final_out updated = %f\n", final_out);
	}


	if (tid == 0) *out = final_out;
}

void callKernel() {
	size_t num_elements = 64;
	size_t size = num_elements * sizeof(float);

	float *a_h = nullptr, *a_d = nullptr;
	float *b_h = nullptr, *b_d = nullptr;
	float cpu_sum = 0.0;

	a_h = (float*)malloc(size);
	b_h = (float*)malloc(1 * sizeof(float));

	for (int i = 0; i < num_elements; ++i){
		a_h[i] = i;
		cpu_sum += i;
	}

	CUDA_CHECK(cudaMalloc(&a_d, size));
	CUDA_CHECK(cudaMalloc(&b_d, 1 * sizeof(float)));
	CUDA_CHECK(cudaMemcpy(a_d, a_h, size, cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemset(b_d, 0, 1 * sizeof(float)));

	kernel<<<1, num_elements>>>(a_d, b_d);
	CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(b_h, b_d, 1 * sizeof(float), cudaMemcpyDeviceToHost));

	std::cout << "CPU Sum = " << cpu_sum << std::endl;
	std::cout << "GPU Sum = " << *b_h << std::endl;

	cudaFree(a_d);
	cudaFree(b_d);
	free(a_h);
	free(b_h);
}