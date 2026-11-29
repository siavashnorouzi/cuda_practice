#include "source.cuh"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>


#define BLOCK_SIZE 16

#define CUDA_CHECK(call) \
	do { \
		cudaError_t err = call; \
		if (err != cudaSuccess) { \
			std::cerr << "Error!\n"; \
			exit(1); \
		} \
	} while(0)

void matmul_cpu(const float* A, const float* B, float* C,
                int M, int K, int N) {
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += A[i * K + k] * B[k * N + j];
      }
      C[i * N + j] = acc;
    }
  }
}	

__global__ void MatMulKernel(const float* __restrict__ A,
														 const float* __restrict__ B,
														 float* __restrict__ C,
														 int M, int N, int P) {
  // A: M x N
	// B: N x P
	// C: M x P 
	int col = blockDim.x * blockIdx.x + threadIdx.x;
	int row = blockDim.y * blockIdx.y + threadIdx.y;

	if (col >= P || row >= M) return;

	// A[row * N + i]
	// B[i * P + col]
	// C[row * P + col]

	float res = 0.0;
	for (int i = 0; i < N; ++i) {
		res += A[row * N + i] * B[i * P + col]; 
	}
	C[row * P + col] = res;

}

__global__ void MatMulKernel_shmem(const float* __restrict__ A,
														 const float* __restrict__ B,
														 float* __restrict__ C,
														 int M, int N, int P) {
	// A: M x N
	// B: N x P
	// C: M x P 
	int col = blockDim.x * blockIdx.x + threadIdx.x;
	int row = blockDim.y * blockIdx.y + threadIdx.y;

	if (col >= P || row >= M) return;
	
	__shared__ float As[BLOCK_SIZE][BLOCK_SIZE + 1];
	__shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE + 1];
	
	float acc = 0.0;

	for (int i = 0; i < N; i += BLOCK_SIZE) {
    int txx = threadIdx.x + i;
    int tyy = threadIdx.y + i;

    if (txx < N) {
      As[threadIdx.y][threadIdx.x] = A[row * N + txx];
    } else {
      As[threadIdx.y][threadIdx.x] = 0.0;
    }

    if (tyy < N) {
      Bs[threadIdx.y][threadIdx.x] = B[tyy * P + col];
    } else {
      Bs[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BLOCK_SIZE; ++k) {
      acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    }

    __syncthreads();
	}

  C[row * P + col] = acc;
}

/// Boilerplate function to launch the kernel
void matmul_gpu(const float* d_A, const float* d_B, float* d_C,
                int M, int K, int N) {
  // 16x16 is a common block size for matmul boilerplate
  dim3 block(16, 16);
  dim3 grid((N + block.x - 1) / block.x,
            (M + block.y - 1) / block.y);

  //MatMulKernel<<<grid, block>>>(d_A, d_B, d_C, M, K, N);
	MatMulKernel_shmem<<<grid, block>>>(d_A, d_B, d_C, M, K, N);
  CUDA_CHECK(cudaGetLastError());
}

void callMatMul() {
	// Problem sizes: C(MxN) = A(MxK) * B(KxN)
  int M = 256;
  int K = 128;
  int N = 512;

  std::cout << "Matrix multiply: (" << M << "x" << K
            << ") * (" << K << "x" << N << ") = ("
            << M << "x" << N << ")\n";

  size_t sizeA = static_cast<size_t>(M) * K;
  size_t sizeB = static_cast<size_t>(K) * N;
  size_t sizeC = static_cast<size_t>(M) * N;

  // Host buffers
  std::vector<float> h_A(sizeA);
  std::vector<float> h_B(sizeB);
  std::vector<float> h_C_cpu(sizeC);
  std::vector<float> h_C_gpu(sizeC);

  // Initialize A and B with random values
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  for (size_t i = 0; i < sizeA; ++i) {
    h_A[i] = dist(rng);
  }
  for (size_t i = 0; i < sizeB; ++i) {
    h_B[i] = dist(rng);
  }

  // Allocate device memory
  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;

  CUDA_CHECK(cudaMalloc(&d_A, sizeA * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, sizeB * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, sizeC * sizeof(float)));

  // Copy A and B to device
  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), sizeA * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), sizeB * sizeof(float), cudaMemcpyHostToDevice));

  // Run GPU matmul
  matmul_gpu(d_A, d_B, d_C, M, K, N);

  // Copy result back to host
  CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, sizeC * sizeof(float), cudaMemcpyDeviceToHost));

  // Run CPU reference
  matmul_cpu(h_A.data(), h_B.data(), h_C_cpu.data(), M, K, N);

  // Compare CPU and GPU results
  double max_abs_diff = 0.0;
  double eps = 1e-3;  // tolerance for float
  bool ok = true;

  for (size_t i = 0; i < sizeC; ++i) {
    double diff = std::fabs(static_cast<double>(h_C_cpu[i]) -
                            static_cast<double>(h_C_gpu[i]));
    if (diff > max_abs_diff) {
      max_abs_diff = diff;
    }
    if (diff > eps) {
      ok = false;
      // You can early break if you like, but here we just record the worst diff
    }
  }

  if (ok) {
    std::cout << "Validation PASSED. Max abs diff = " << max_abs_diff << "\n";
  } else {
    std::cout << "Validation FAILED. Max abs diff = " << max_abs_diff << "\n";
  }

  // Clean up
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
}