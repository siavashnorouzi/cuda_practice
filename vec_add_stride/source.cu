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
	int stride = gridDim.x * blockDim.x;
	
	//c[idx] = a[idx] + b[idx];

	for (int i = idx; i < size; i += stride) {
		c[i] = a[i] + b[i];
	}
}

void callAdd() {
	int N = 1 << 20; // 1M elements
	size_t size = N * sizeof(float);
	
	float *A, *B, *C, *tmp;
	cudaMallocManaged(&A, size);
	cudaMallocManaged(&B, size);
	cudaMallocManaged(&C, size);
	cudaMallocManaged(&tmp, size);

	for (int i = 0; i < N; ++i) {
		A[i] = 1.0f;
		B[i] = 2.0f;
	}

	int threadsPerBlock = 256;
	int numBlocks = 80 * 32;//(N + threadsPerBlock - 1) / threadsPerBlock;

	addVectors<<<numBlocks, threadsPerBlock>>>(A, B, C, N);
	cudaDeviceSynchronize();

	std::cout << "C[0] = " << C[0] << ", C[N - 1] = " << C[N - 1] << std::endl;

	for (int i = 0; i < N; ++i) {
		tmp[i] = A[i] + B[i];
	}

	std::cout << "tmp[0] = " << tmp[0] << ", tmp[N - 1] = " << tmp[N - 1] << std::endl;

	cudaFree(A);
	cudaFree(B);
	cudaFree(C);
	cudaFree(tmp);
}
