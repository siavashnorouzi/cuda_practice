#include "source.cuh"
#include <iostream>
#include <vector>

#define CUDA_CHECK(x) do { \
  cudaError_t err = (x); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    std::exit(1); \
  } \
} while(0)

void convolve1d_same_cpu(const float* x, int N,
												 const float* h, int K,
												 float* y){
	const int R = K / 2;
	
	for (int i = 0; i < N; ++i) {
		float acc = 0.0f;
		for (int k = 0; k < K; ++k) {
			int start = i - R + k;
			if (start >= 0 && start < N) {
				acc += x[start] * h[k];				
			}
		}

		y[i] = acc;
	}
}

__global__ void convolve1d_same_naive(const float* __restrict__ x, int N,
											const float* __restrict__ h, int K,
											float* __restrict__ y) {
	int idx = blockDim.x * blockIdx.x + threadIdx.x;
	if (idx >= N) return;
 
	const int R = K / 2;

	float acc = 0.0f;

	#pragma unroll 4
	for (int k = 0; k < K; ++k) {
		int start = idx - R + k;
		if (start >= 0 && start < N) {
			acc += x[start] * h[k];
		}
	}

	y[idx] = acc;
}

__global__ void convolve1d_same_shmem(const float* __restrict__ x, int N,
											const float* __restrict__ h, int K,
											float* __restrict__ y) {
	int idx = blockDim.x * blockIdx.x + threadIdx.x;
	if (idx >= N) return;
 
	const int R = K / 2;

	extern __shared__ float shmem[];

	int t = threadIdx.x;
	int blockStart = blockIdx.x * blockDim.x;
	int tileStart = blockStart - R;
  int tileSize = blockDim.x + (K - 1);

  for (int k = t; k < tileSize; k += blockDim.x) {
    int gidx = tileStart + k;
    
    if (gidx >= 0 && gidx < N) {
      shmem[k] = x[gidx];
    } else {
      shmem[k] = 0.0f;
    }
  }

  __syncthreads();


  float acc = 0.0;
  #pragma unroll 4
  for (int k = 0; k < K; ++k) {
    acc += shmem[t + k] * h[k];
  }

  y[idx] = acc;

}

void callKernel() {
	// Tiny example you can check by hand:
  // x = [1,2,3,4], h = [1,0,-1]  => y = [-2,-2,-2,3]
  std::vector<float> x = {1,2,3,4};
  std::vector<float> h = {1,0,-1};
  const int N = (int)x.size();
  const int K = (int)h.size();

  std::vector<float> y_cpu(N, 0.0f), y_gpu(N, 0.0f);

  // CPU reference
  convolve1d_same_cpu(x.data(), N, h.data(), K, y_cpu.data());

  // --- GPU setup
  float *dx=nullptr, *dh=nullptr, *dy=nullptr;
  CUDA_CHECK(cudaMalloc(&dx, N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dh, K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dy, N * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dx, x.data(), N * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dh, h.data(), K * sizeof(float), cudaMemcpyHostToDevice));

  // Launch naive kernel
  int threads = 128;
  int blocks  = (N + threads - 1) / threads;
  int radius = K / 2;
  int shmem_size = (threads + 2 * radius) * sizeof(float);
  //convolve1d_same_naive<<<blocks, threads>>>(dx, N, dh, K, dy);
  convolve1d_same_shmem<<<blocks, threads, shmem_size>>>(dx, N, dh, K, dy);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(y_gpu.data(), dy, N * sizeof(float), cudaMemcpyDeviceToHost));

  // Compare & print
  float max_abs_diff = 0.0f;
  for (int i = 0; i < N; ++i) max_abs_diff = fmaxf(max_abs_diff, fabsf(y_cpu[i] - y_gpu[i]));

  printf("x:   ");
  for (float v : x) printf("%g ", v);
  printf("\nh:   ");
  for (float v : h) printf("%g ", v);
  printf("\nCPU: ");
  for (float v : y_cpu) printf("%g ", v);
  printf("\nGPU: ");
  for (float v : y_gpu) printf("%g ", v);
  printf("\nmax |cpu-gpu| = %.6f\n", max_abs_diff);

  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dh));
  CUDA_CHECK(cudaFree(dy));
}