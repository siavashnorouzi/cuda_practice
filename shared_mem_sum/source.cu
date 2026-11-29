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

__global__ void addVectors(float* a, float* b, float* c, size_t size) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  float val = 0;

  if (idx < size) val = a[idx] + b[idx];

	extern __shared__ float shmem[];
	shmem[threadIdx.x] = val;

	__syncthreads();

	for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
		if (threadIdx.x < stride) {
			shmem[threadIdx.x] += shmem[threadIdx.x + stride];
		}
		__syncthreads();
	}

	if (threadIdx.x == 0) {
		c[blockIdx.x] = shmem[0];
	}

}

__inline__ __device__
float warpReduceSum(float val) {
	for (int offset = 16; offset > 0; offset >>= 1) {
		val += __shfl_down_sync(0xffffffff, val, offset);
	}

	return val;
}

__global__ void addVectorsWarp(float* a, float* b, float* c, size_t size) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

	float val = 0.0f;

	if (idx < size) val = a[idx] + b[idx];
	__shared__ float shmem[32];

	val = warpReduceSum(val);

	if ((threadIdx.x & 31) == 0) {
		shmem[threadIdx.x >> 5] = val;
	}

	__syncthreads();

	if (threadIdx.x < (blockDim.x >> 5)) {
		val = shmem[threadIdx.x];
		val = warpReduceSum(val);
	}

	if (threadIdx.x == 0) {
		c[blockIdx.x] = val;
	}
}

void callAdd() {
	size_t array_size = 50;
	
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

	uint threads_per_block = 64;
  uint blocks_per_grid =
			(array_size + threads_per_block - 1) / threads_per_block;
	size_t shared_mem_bytes = threads_per_block	 * sizeof(float);

	c_host = (float*) malloc(threads_per_block * sizeof(float));	
	CUDA_CHECK(cudaMalloc(&c_d, sizeof(float) * threads_per_block));	

	/*addVectors<<<blocks_per_grid,
							 threads_per_block,
							 shared_mem_bytes>>>(a_d, b_d, c_d, array_size);*/

	addVectorsWarp<<<blocks_per_grid,
							 threads_per_block>>>(a_d, b_d, c_d, array_size);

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

	std::cout << "blocks_per_grid = " << blocks_per_grid << "\n";

	free(a_host); free(b_host); free(c_host);
	cudaFree(a_d); cudaFree(b_d); cudaFree(c_d);
}