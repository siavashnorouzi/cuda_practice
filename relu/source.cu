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

float cpu_relu(float x) {
	return (x > 0)? x : 0;
}

__device__ __forceinline__ 
float gpu_relu(float x) {
	return (x > 0)? x : 0;
}

void cpu_equiv(float* a, float* b, float* bias, float* c, size_t size) {
	for (size_t i = 0; i < size; ++i) {
		c[i] = cpu_relu(a[i] * b[i] + bias[i]);
	}
}

__global__ void kernel(float* a, float* b, float* bias, float* c, size_t size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (idx >= size) {
		printf("Oops!!!\n");
		return;
	}

	c[idx] = gpu_relu(a[idx] * b[idx] + bias[idx]);
}

void callKernel() {
	size_t array_size = 3200;
	
	float* a_host = nullptr;
	float* b_host = nullptr;
	float* bias_host = nullptr;
	float* c_host = nullptr;
	float* c_host_val = nullptr;

	a_host = (float*) malloc(array_size * sizeof(float));
	b_host = (float*) malloc(array_size * sizeof(float));
	bias_host = (float*) malloc(array_size * sizeof(float));
	c_host = (float*) malloc(array_size * sizeof(float));
	c_host_val = (float*) malloc(array_size * sizeof(float));

	for (size_t i = 0; i < array_size; ++i) {
		a_host[i] = static_cast<float>(i * 2);
		b_host[i] = static_cast<float>(i * 3);
		bias_host[i] = 6.0;
	}

	float* a_d;
	float* b_d;
	float* bias_device;
	float* c_d;

	CUDA_CHECK(cudaMalloc(&a_d, sizeof(float) * array_size));
	CUDA_CHECK(cudaMalloc(&b_d, sizeof(float) * array_size));
	CUDA_CHECK(cudaMalloc(&bias_device, sizeof(float) * array_size));
	CUDA_CHECK(cudaMalloc(&c_d, sizeof(float) * array_size));

	CUDA_CHECK(cudaMemcpy(a_d, a_host,
						 array_size * sizeof(float),
						 cudaMemcpyHostToDevice));
	CUDA_CHECK(cudaMemcpy(b_d, b_host,
												array_size * sizeof(float),
												cudaMemcpyHostToDevice));

	CUDA_CHECK(cudaMemcpy(bias_device, bias_host,
												array_size * sizeof(float),
												cudaMemcpyHostToDevice));											

	uint threads_per_block = 16;
  uint blocks_per_grid =
			(array_size + threads_per_block - 1) / threads_per_block;

	kernel<<<blocks_per_grid, threads_per_block>>>(a_d, b_d, bias_device,
																								c_d, array_size);

	CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

	CUDA_CHECK(cudaMemcpy(c_host, c_d,
						 array_size * sizeof(float),
						 cudaMemcpyDeviceToHost));

	cpu_equiv(a_host, b_host, bias_host, c_host_val, array_size);	 

	for (size_t i = 0; i < array_size; ++i){
		//std::cout << c_host[i] << " ";
		if (std::abs(c_host[i] - c_host_val[i]) > 1e5f) {
			std::cerr << "Error! " << c_host[i] << " vs " << c_host_val[i] << "\n";
		}
	}

	std::cout << std::endl;

	free(a_host); free(b_host); 
	free(c_host); free(c_host_val); free(bias_host);
	cudaFree(a_d); cudaFree(b_d);
	cudaFree(c_d); cudaFree(bias_device);
}