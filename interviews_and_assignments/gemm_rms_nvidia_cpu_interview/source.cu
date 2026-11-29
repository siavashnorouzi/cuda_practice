#include "source.cuh"
#include <iostream>
#include <vector>

#define BS 16

#define CUDA_CHECK(call) \
	do { \
		cudaError_t err = call; \
		if (err != cudaSuccess) { \
			std::cerr << "Error!\n"; \
			exit(1); \
		} \
	} while(0)

__global__ void gemm_rms_kernel(
    const float* A,             // [M x N]
    const float* B,             // [N x P]
    const float* affine_weight, // [P]
    float* C,                   // [M x P]
    int M,
    int N,
    int P
) {
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	int row = blockIdx.y * blockDim.y + threadIdx.y;

	// A: M x N
	// B: N x P
	// C: M x P

	if (col >= P || row >= M) return;

	__shared__ float As[BS][BS + 1];
	__shared__ float Bs[BS][BS + 1];
	__shared__ float squared_gemm[BS][BS + 1];
	__shared__ float sum_squared[BS];

	float acc = 0.0;

	for (int k = 0; k < N; k += BS) {
		int txx = threadIdx.x + k;
		int tyy = threadIdx.y + k;

		if (txx < P) {
			As[threadIdx.y][threadIdx.x] = A[row * N + txx];
		} else {
			As[threadIdx.y][threadIdx.x] = 0.0f;
		}

		if (tyy < N) {
			Bs[threadIdx.y][threadIdx.x] = B[tyy * P + col];
		} else {
			Bs[threadIdx.y][threadIdx.x] = 0.0f;
		}
		__syncthreads();

		#pragma unroll
		for (int i = 0; i < BS; ++i) {
			acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];	// GEMM is done here
		}
	}

	//C[row * P + col] = acc;
	squared_gemm[threadIdx.y][threadIdx.x] = acc * acc;

	__syncthreads();


}

void callKernel() {
    // ---- Hard-coded dimensions ----
    constexpr int M = 2;
    constexpr int N = 3;
    constexpr int P = 2;

    // ---- Host data (row-major) ----
    std::vector<float> h_A = {
        1.f, 2.f, 3.f,
        4.f, 5.f, 6.f
    }; // 2 x 3

    std::vector<float> h_B = {
        1.f, 2.f,
        3.f, 4.f,
        5.f, 6.f
    }; // 3 x 2

    std::vector<float> h_affine = {
        1.f, 1.f
    }; // P

    std::vector<float> h_C(M * P, 0.f); // output

    // ---- Device memory ----
    float *d_A = nullptr;
    float *d_B = nullptr;
    float *d_affine = nullptr;
    float *d_C = nullptr;

    cudaMalloc(&d_A, M * N * sizeof(float));
    cudaMalloc(&d_B, N * P * sizeof(float));
    cudaMalloc(&d_affine, P * sizeof(float));
    cudaMalloc(&d_C, M * P * sizeof(float));

    cudaMemcpy(d_A, h_A.data(), M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), N * P * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_affine, h_affine.data(), P * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_C, 0, M * P * sizeof(float));

    // ---- Kernel launch (placeholder config) ----
    dim3 blockDim(256);
    dim3 gridDim((M * P + blockDim.x - 1) / blockDim.x);

    gemm_rms_kernel<<<gridDim, blockDim>>>(
        d_A,
        d_B,
        d_affine,
        d_C,
        M,
        N,
        P
    );

    cudaDeviceSynchronize();

    // ---- Copy result back (optional) ----
    cudaMemcpy(h_C.data(), d_C, M * P * sizeof(float), cudaMemcpyDeviceToHost);

		for (const float data : h_C) {
			std::cout << data << " ";
		}
		std::cout << "\n";

    // ---- Cleanup ----
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_affine);
    cudaFree(d_C);
}