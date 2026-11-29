#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace nvcuda;

#define CUDA_CHECK(call)                                               \
  do {                                                                 \
    cudaError_t err__ = (call);                                        \
    if (err__ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, \
              __LINE__, cudaGetErrorString(err__));                    \
      exit(EXIT_FAILURE);                                              \
    }                                                                  \
  } while (0)

// Problem size: in is ROWS x COLS (row-major), out is COLS x ROWS (row-major).
constexpr int ROWS = 4096;
constexpr int COLS = 4096;

constexpr int TILE_DIM = 32;
constexpr int BLOCK_ROWS = 8;

constexpr int WARMUP_ITERS = 3;
constexpr int TIMED_ITERS = 20;

// out[c * rows + r] = in[r * cols + c]
__global__ void transpose(float* __restrict__ out, const float* __restrict__ in,
                          int rows, int cols) {
  const size_t col = TILE_DIM * blockIdx.x + threadIdx.x;
  const size_t row = TILE_DIM * blockIdx.y + threadIdx.y;
  const size_t out_col = TILE_DIM * blockIdx.y + threadIdx.x;
  const size_t out_row = TILE_DIM * blockIdx.x + threadIdx.y;

  const size_t x = threadIdx.x;
  const size_t y = threadIdx.y;

  __shared__ float shmem[TILE_DIM][TILE_DIM + 1];

  for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
    if (col < cols && row + j < rows) {
      shmem[y + j][x] = in[(row + j) * cols + col];
    }
  }
  __syncthreads();

  for (size_t j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
    if (out_col < rows && out_row < cols) {
      out[(out_row + j) * rows + out_col] = shmem[x][y + j];
    }
  }
}

void transpose_cpu(std::vector<float>& out, const std::vector<float>& in,
                   int rows, int cols) {
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      out[(size_t)c * rows + r] = in[(size_t)r * cols + c];
}

bool verify(const std::vector<float>& ref, const std::vector<float>& got) {
  for (size_t i = 0; i < ref.size(); ++i) {
    if (ref[i] != got[i]) {
      fprintf(stderr, "Mismatch at %zu: expected %f, got %f\n", i, ref[i],
              got[i]);
      return false;
    }
  }
  return true;
}

int main() {
  const size_t n = (size_t)ROWS * COLS;
  const size_t bytes = n * sizeof(float);

  // Host init
  std::vector<float> h_in(n), h_out(n, 0.0f), h_ref(n);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto& v : h_in) v = dist(rng);

  transpose_cpu(h_ref, h_in, ROWS, COLS);

  // Device buffers
  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out, 0, bytes));

  // Launch config: one block per TILE_DIM x TILE_DIM tile of the input
  dim3 block(TILE_DIM, BLOCK_ROWS);
  dim3 grid((COLS + TILE_DIM - 1) / TILE_DIM, (ROWS + TILE_DIM - 1) / TILE_DIM);

  // Warmup + correctness
  for (int i = 0; i < WARMUP_ITERS; ++i)
    transpose<<<grid, block>>>(d_out, d_in, ROWS, COLS);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  bool ok = verify(h_ref, h_out);
  printf("Correctness: %s\n", ok ? "PASS" : "FAIL");

  // Timing
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < TIMED_ITERS; ++i)
    transpose<<<grid, block>>>(d_out, d_in, ROWS, COLS);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  ms /= TIMED_ITERS;

  // Effective bandwidth: read n + write n floats
  double gbps = (2.0 * bytes) / (ms * 1e-3) / 1e9;
  printf("Size: %d x %d | Time: %.4f ms | Bandwidth: %.2f GB/s\n", ROWS, COLS,
         ms, gbps);

  // Cleanup
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
