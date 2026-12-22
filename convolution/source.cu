#include <iostream>
#include <vector>

#include "source.cuh"

#define CUDA_CHECK(x)                                               \
  do {                                                              \
    cudaError_t err = (x);                                          \
    if (err != cudaSuccess) {                                       \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(err));                             \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

void convolve1d_same_cpu(const float* x, int N, const float* h, int K,
                         float* y) {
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

__global__ void convolve1d_naive(const float* __restrict__ img, int H, int W,
                                 const float* __restrict__ filter, int K,
                                 float* __restrict__ out) {
  const int col = blockDim.x * blockIdx.x + threadIdx.x;
  const int row = blockDim.y * blockIdx.y + threadIdx.y;
  const int outW = W - K + 1;
  if (col >= outW || row >= H) return;
  float sum = 0.0f;

  for (int i = 0; i < K; ++i) {
    sum += img[row * W + col + i] * filter[i];
  }
  out[row * outW + col] = sum;
}

constexpr int TILE_SIZE = 32;

// Strategy 1: Each shmem is as big as the cuda block
__global__ void convolve1d_shmem_1(const float* __restrict__ img, int H, int W,
                                   const float* __restrict__ filter, int K,
                                   float* __restrict__ out) {
  const int row = blockDim.y * blockIdx.y + threadIdx.y;
  const int outW = W - K + 1;
  const int outTile = TILE_SIZE - K + 1;
  const int col = outTile * blockIdx.x + threadIdx.x;
  __shared__ float shmem[TILE_SIZE];
  if (col < W && row < H) {
    shmem[threadIdx.x] = img[row * W + col];
  }
  __syncthreads();

  if (threadIdx.x >= outTile || col >= outW || row >= H) return;

  float sum = 0.0f;

  for (int i = 0; i < K; ++i) {
    sum += shmem[i + threadIdx.x] * filter[i];
  }
  out[row * outW + col] = sum;
}

// CPU reference for convolve1d_same_naive_2: each row of the H x W image is
// convolved ("valid", no padding) with the K-tap filter -> H x (W - K + 1).
void convolve1d_rows_valid_cpu(const float* img, int H, int W,
                               const float* filter, int K, float* out) {
  const int outW = W - K + 1;
  for (int row = 0; row < H; ++row) {
    for (int col = 0; col < outW; ++col) {
      float sum = 0.0f;
      for (int i = 0; i < K; ++i) sum += img[row * W + col + i] * filter[i];
      out[row * outW + col] = sum;
    }
  }
}

void callKernel() {
  // Small example you can check by hand: img[r][c] = r * W + c + 1,
  // filter = [1, 0, -1]  => every output is -2.
  const int H = 4;
  const int W = 8;
  std::vector<float> filter = {1, 0, -1};
  const int K = (int)filter.size();
  const int outW = W - K + 1;

  std::vector<float> img(H * W);
  for (int i = 0; i < H * W; ++i) img[i] = (float)(i + 1);

  std::vector<float> out_cpu(H * outW, 0.0f), out_gpu(H * outW, 0.0f);

  // CPU reference
  convolve1d_rows_valid_cpu(img.data(), H, W, filter.data(), K, out_cpu.data());

  // --- GPU setup
  float *d_img = nullptr, *d_filter = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_img, H * W * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_filter, K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, H * outW * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_img, img.data(), H * W * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_filter, filter.data(), K * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0, H * outW * sizeof(float)));

  // Launch: kernel uses x -> output column (outW), y -> row (H)
  dim3 block(TILE_SIZE);
  dim3 grid((W + block.x - 1) / block.x, H);
  // convolve1d_naive<<<grid, block>>>(d_img, H, W, d_filter, K, d_out);
  convolve1d_shmem_1<<<grid, block>>>(d_img, H, W, d_filter, K, d_out);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out_gpu.data(), d_out, H * outW * sizeof(float),
                        cudaMemcpyDeviceToHost));

  // Compare & print
  float max_abs_diff = 0.0f;
  for (int i = 0; i < H * outW; ++i)
    max_abs_diff = fmaxf(max_abs_diff, fabsf(out_cpu[i] - out_gpu[i]));

  printf("img (%d x %d):\n", H, W);
  for (int r = 0; r < H; ++r) {
    for (int c = 0; c < W; ++c) printf("%5g ", img[r * W + c]);
    printf("\n");
  }
  printf("filter: ");
  for (float v : filter) printf("%g ", v);
  printf("\nCPU (%d x %d):\n", H, outW);
  for (int r = 0; r < H; ++r) {
    for (int c = 0; c < outW; ++c) printf("%5g ", out_cpu[r * outW + c]);
    printf("\n");
  }
  printf("GPU (%d x %d):\n", H, outW);
  for (int r = 0; r < H; ++r) {
    for (int c = 0; c < outW; ++c) printf("%5g ", out_gpu[r * outW + c]);
    printf("\n");
  }
  printf("max |cpu-gpu| = %.6f\n", max_abs_diff);

  CUDA_CHECK(cudaFree(d_img));
  CUDA_CHECK(cudaFree(d_filter));
  CUDA_CHECK(cudaFree(d_out));
}
