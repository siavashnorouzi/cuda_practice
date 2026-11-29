#include "source.cuh"
#include <cassert>
#include <iostream>
#include <vector>

#define BS 1024

#define CUDA_CHECK(x) do { \
  cudaError_t err = (x); \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    std::exit(1); \
  } \
} while(0)

__inline__ __device__
float warpReduceSum(float val) {
	for (int offset = 16; offset > 0; offset >>= 1) {
		val += __shfl_down_sync(0xffffffff, val, offset);
	}

	//printf("Returning val for threadIdx.x = %d, \t blockIdx.x = %d \t, val = %f\n", threadIdx.x, blockIdx.x, val);
	return val;
}

// Only good when N = BS
__global__ void rmsNorm1D(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,  // optional scale (can be nullptr)
    int N,
    float epsilon
) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  float init_val = 0.0f;

  if (idx < N) {
    init_val = input[idx];
  }
  float sq_val = init_val * init_val;
  sq_val = warpReduceSum(sq_val);

  __shared__ float shmem[BS];

  if ((threadIdx.x & 31) == 0) {
    shmem[threadIdx.x >> 5] = sq_val;
  }

  __syncthreads();

  if (threadIdx.x < (blockDim.x >> 5)) {
    sq_val = shmem[threadIdx.x];
    sq_val = warpReduceSum(sq_val);
  }

  __shared__ float global_rms;

  if (threadIdx.x == 0) {
    global_rms = sqrtf(sq_val / static_cast<float>(N) + epsilon);
  }

  __syncthreads();

  if (global_rms != 0.0f && (idx < N)) {
    output[idx] = init_val / global_rms;
  }
}

// For when N > BS
__global__ void rmsNorm1D_2(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,  // optional scale (can be nullptr)
    int N,
    float epsilon
) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  float init_value = 0.0f;

  if (idx < N) {
    init_value = input[idx];
  }

  float sq_val = 0.0f;

  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    float in = input[i];
    sq_val += in * in;
  }

  sq_val = warpReduceSum(sq_val);

  __shared__ float shmem[BS];

  if ((threadIdx.x & 31) == 0) {
    shmem[threadIdx.x >> 5] = sq_val;
  }

  __syncthreads();

  if (threadIdx.x < (blockDim.x >> 5)) {
    sq_val = shmem[threadIdx.x];
    sq_val = warpReduceSum(sq_val);
  }

  __shared__ float global_rms;

  if (threadIdx.x == 0) {
    global_rms = sqrtf(sq_val / static_cast<float>(N) + epsilon);
  }

  __syncthreads();

  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    output[i] = init_value / global_rms;
  }

}

void callKernel() {
  // -----------------------------
  // Problem configuration
  // -----------------------------
  const int N = BS;
  const float epsilon = 1e-5f;

  // -----------------------------
  // Host allocations
  // -----------------------------
  std::vector<float> h_input(N);
  std::vector<float> h_output(N);
  std::vector<float> h_gamma(N);

  // Initialize host data
  for (int i = 0; i < N; ++i) {
      h_input[i] = static_cast<float>(i % 13 - 6);  // arbitrary values
      h_gamma[i] = 1.0f;                            // identity scale
  }

  // -----------------------------
  // Device allocations
  // -----------------------------
  float* d_input  = nullptr;
  float* d_output = nullptr;
  float* d_gamma  = nullptr;

  cudaMalloc(&d_input,  N * sizeof(float));
  cudaMalloc(&d_output, N * sizeof(float));
  cudaMalloc(&d_gamma,  N * sizeof(float));

  // -----------------------------
  // Copy host → device
  // -----------------------------
  cudaMemcpy(d_input, h_input.data(), N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_gamma, h_gamma.data(), N * sizeof(float), cudaMemcpyHostToDevice);

  // -----------------------------
  // Kernel launch
  // -----------------------------
  const int threadsPerBlock = BS;
  const int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

  // rmsNorm1D<<<blocks, threadsPerBlock>>>(
  //     d_input,
  //     d_output,
  //     d_gamma,
  //     N,
  //     epsilon
  // );

  rmsNorm1D_2<<<blocks, threadsPerBlock>>>(
      d_input,
      d_output,
      d_gamma,
      N,
      epsilon
  );

  // -----------------------------
  // Error handling & sync
  // -----------------------------
  cudaError_t err = cudaGetLastError();
  assert(err == cudaSuccess);

  cudaDeviceSynchronize();

  // -----------------------------
  // Copy device → host
  // -----------------------------
  cudaMemcpy(h_output.data(), d_output, N * sizeof(float), cudaMemcpyDeviceToHost);

  // -----------------------------
  // (Optional) sanity print
  // -----------------------------
  std::cout << "Output[0..4]: ";
  for (int i = 0; i < 5; ++i) {
      std::cout << h_output[i] << " ";
  }
  std::cout << std::endl;

  // -----------------------------
  // Cleanup
  // -----------------------------
  cudaFree(d_input);
  cudaFree(d_output);
  cudaFree(d_gamma);
}
