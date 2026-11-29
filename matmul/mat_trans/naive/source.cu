#include "source.cuh"

#include <functional>
#include <iostream>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cassert>

#ifndef TILE_DIM
#define TILE_DIM   32
#endif
#ifndef BLOCK_ROWS
#define BLOCK_ROWS 8
#endif

#define CUDA_CHECK(call) \
	do { \
		cudaError_t err = call; \
		if (err != cudaSuccess) { \
			std::cerr << "Error!\n"; \
			exit(1); \
		} \
	} while(0)

__global__ void transpose_naive(const float* __restrict__ in,
                                float* __restrict__ out,
                                int M, int N) { // in: MxN, out: NxM
  int row = blockDim.y * blockIdx.y + threadIdx.y;
	int col = blockDim.x * blockIdx.x + threadIdx.x;

	if (row < M && col < N) {
		out[col * M + row] = in[row * N + col];
	}
}

__global__ void transpose_tiled(const float* __restrict__ in,
                                float* __restrict__ out,
                                int M, int N) { // in: MxN, out: NxM
  int y = blockIdx.y * TILE_DIM + threadIdx.y;
	int x = blockIdx.x * TILE_DIM + threadIdx.x;

  if (x >= N || y >= M) return;

  __shared__ float shmem[TILE_DIM][TILE_DIM + 1];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  
  // Each block is 4 rows and 32 cols
  #pragma unroll
  for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
    int yy = y + i;
    int xx = x;
    if (yy < M && xx < N) shmem[ty + i][tx] = in[yy * N + xx];
  }
  __syncthreads();

  int xo = blockIdx.y * TILE_DIM + threadIdx.x;
  int yo = blockIdx.x * TILE_DIM + threadIdx.y;

  #pragma unroll
  for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS) {
    int yyo = yo + i;
    if (xo < M && yo < N) out[yyo * M + xo] = shmem[tx][ty + i];
  }

}


static void fill_pattern(std::vector<float>& h, int M, int N) {
  // Unique per (row, col) so transpose check is exact
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c)
      h[r * N + c] = float(r * 1000003 + c); // large prime stride
}

static bool check_transpose(const std::vector<float>& in,
                            const std::vector<float>& out,
                            int M, int N) {
  // out is N×M and must satisfy out[c*M + r] == in[r*N + c]
  for (int r = 0; r < M; ++r) {
    for (int c = 0; c < N; ++c) {
      float a = in[r * N + c];
      float b = out[c * M + r];
      if (a != b) {
        fprintf(stderr, "Mismatch at (r=%d,c=%d): in=%g out=%g\n", r, c, a, b);
        return false;
      }
    }
  }
  return true;
}

static float time_ms(std::function<void()> fn, int iters = 10, int warmup = 3) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  // Warmup
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  // Timed
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return ms / iters;
}

void callAdd() {
	int M = 4096; // rows
  int N = 4096; // cols
  /*if (argc == 3) {
    M = std::atoi(argv[1]);
    N = std::atoi(argv[2]);
  }*/
  printf("Testing transpose on %d x %d (in: MxN, out: NxM)\n", M, N);

  const size_t bytes_in  = size_t(M) * size_t(N) * sizeof(float);
  const size_t bytes_out = size_t(M) * size_t(N) * sizeof(float); // same count

  // Host buffers
  std::vector<float> h_in(M * N);
  std::vector<float> h_out(N * M);

  fill_pattern(h_in, M, N);

  // Device buffers
  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, bytes_in));
  CUDA_CHECK(cudaMalloc(&d_out, bytes_out));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes_in, cudaMemcpyHostToDevice));

  // Common launch shapes
  dim3 block_naive(16, 16);
  dim3 grid_naive( (N + block_naive.x - 1) / block_naive.x,
                   (M + block_naive.y - 1) / block_naive.y );

  dim3 block_tiled(TILE_DIM, BLOCK_ROWS); // e.g., 32x8=256
  dim3 grid_tiled( (N + TILE_DIM - 1) / TILE_DIM,
                   (M + TILE_DIM - 1) / TILE_DIM );

  auto gbytes = [&](float ms) {
    // Effective bytes moved = read + write
    double bytes = 2.0 * double(M) * double(N) * sizeof(float);
    return (bytes / 1e9) / (ms / 1e3); // GB/s
  };

  // --- 1) Naïve ---
  CUDA_CHECK(cudaMemset(d_out, 0, bytes_out));
  auto run_naive = [&]() {
    transpose_naive<<<grid_naive, block_naive>>>(d_in, d_out, M, N);
  };
  float ms_naive = time_ms(run_naive);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes_out, cudaMemcpyDeviceToHost));
  bool ok_naive = check_transpose(h_in, h_out, M, N);
  printf("[naive]     %7.3f ms, %7.2f GB/s  %s\n",
         ms_naive, gbytes(ms_naive), ok_naive ? "OK" : "FAIL");

  // --- 2) Tiled (shared mem, but no padding) ---
  CUDA_CHECK(cudaMemset(d_out, 0, bytes_out));
  auto run_tiled = [&]() {
    transpose_tiled<<<grid_tiled, block_tiled>>>(d_in, d_out, M, N);
  };
  float ms_tiled = time_ms(run_tiled);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes_out, cudaMemcpyDeviceToHost));
  bool ok_tiled = check_transpose(h_in, h_out, M, N);
  printf("[tiled]     %7.3f ms, %7.2f GB/s  %s\n",
         ms_tiled, gbytes(ms_tiled), ok_tiled ? "OK" : "FAIL");

  // --- 3) Tiled + no-bank-conflicts (+1 padding) ---
  /*CUDA_CHECK(cudaMemset(d_out, 0, bytes_out));
  auto run_nobank = [&]() {
    transpose_tiled_nobank<<<grid_tiled, block_tiled>>>(d_in, d_out, M, N);
  };
  float ms_nobank = time_ms(run_nobank);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes_out, cudaMemcpyDeviceToHost));
  bool ok_nobank = check_transpose(h_in, h_out, M, N);
  printf("[nobank]    %7.3f ms, %7.2f GB/s  %s\n",
         ms_nobank, gbytes(ms_nobank), ok_nobank ? "OK" : "FAIL");*/

  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaDeviceSynchronize());
}
