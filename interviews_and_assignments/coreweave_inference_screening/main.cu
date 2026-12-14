#include "Echo.hpp"
#include <iostream>

int main() {
    Echo echo;
    for (int i = 0; i < 5; ++i) {
        std::cout << echo.repeat("Hello, World!") << std::endl;
    }
    return 0;
}

// A: N * K
// B: K * M
// C: N * M

__global__ void matMul(const float* __restric__ a,
                      const float* __restric__ b,
                      float* __restric__ c,
                      const int M,
                      const int N,
                      const int K)
{
  // reduction in k
  const int row = blockDim.x * blockIdx.x + threadIdx.x;
  const int col = blockDim.y * blockIdx.y + threadIdx.y;

  if (row >= N || col >= M) return;

  for (int k = 0; k < K; ++k)
  {
    C[col * N + row] += A[row * K + k] * B[k * N + col];
  }
}

void doMatMul()
{
  // A: N * K
  // B: K * M
  // C: N * M
  const int M = 4096
  const int N = 4096
  const int K = 4096;

  float* a_d = nullptr;
  float* b_d = nullptr;
  float* c_d = nullptr;

  float* a_h = nullptr;
  float* b_h = nullptr;
  float* c_h = nullptr;


  cudaMalloc(&a, sizeof(float) * N * K);
  cudaMalloc(&b, sizeof(float) * K * M);
  cudaMalloc(&c, sizeof(float) * N * M);

  cudaMemset(a, 0.0f, sizeof(float) * N * K);
  // B, C for device

  a = (float*)malloc(sizeof(float) * N * K);


  dim3 block{256, 256};
  dim3 grid{(N + (block.x - 1) / block.x), (M + (block.y - 1) / block.y)};

  matMul<<<grid, block, stream>>(a_d, b_d, c_d, M, N, K);

  // error checking
  cudaDeviceSeynchtronize(stream);

  // kernel 2

  // 

}
