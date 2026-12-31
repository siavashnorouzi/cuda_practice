#include <cassert>
#include <iostream>
#include <vector>

#include "source.cuh"

__global__ void rmsnorm_thread_per_row(const float* __restrict__ X,
                                       const float* __restrict__ gamma,
                                       float* __restrict__ Y, int M, int K,
                                       float eps) {
  // X: M x K
  // gamma: 1 x K
  // Not a GEMM or GEMV

  const int row = blockDim.y * blockIdx.y + threadIdx.y;
  if (row >= M) return;

  float squared_sum = 0.0f;
  for (int k = 0; k < K; ++k) {
    float x = X[row * K + k];
    squared_sum += x * x;
  }

  float denom = rsqrtf(squared_sum / K + eps);

  for (int k = 0; k < K; ++k) {
    Y[row * K + k] = (X[row * K + k]) * gamma[k] * denom;
  }
}

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

__device__ __forceinline__ float warp_broadcast(float v, int src_lane = 0) {
  return __shfl_sync(0xffffffffu, v, src_lane);
}

constexpr int threads_per_warp = 32;
constexpr int warps_per_block = 1;

__global__ void rmsnorm_warp_per_row(const float* __restrict__ X,
                                     const float* __restrict__ gamma,
                                     float* __restrict__ Y, int M, int K,
                                     float eps) {
  const int row = blockDim.y * blockIdx.y + threadIdx.y;
  const int lane = threadIdx.x;

  if (row >= M) return;

  float squared_sum = 0.0f;
  
  for (int k = 0; k < K; k += warps_per_block * threads_per_warp) {
    float x = X[row * K + k + lane];
    squared_sum += x * x;
  }

  squared_sum = warp_reduce_sum(squared_sum);

  squared_sum = warp_broadcast(squared_sum);

  float denom = rsqrtf(squared_sum / K + eps);

  for (int k = 0; k < K; k += warps_per_block * threads_per_warp) {
    Y[row * K + k + lane] = (X[row * K + k + lane]) * gamma[k + lane] * denom;
  }
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#define CUDA_CHECK(call)                                          \
  do {                                                            \
    cudaError_t err_ = (call);                                    \
    if (err_ != cudaSuccess) {                                    \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n",            \
                   cudaGetErrorString(err_), __FILE__, __LINE__); \
      std::exit(EXIT_FAILURE);                                    \
    }                                                             \
  } while (0)

// Reference RMSNorm: Y[r, k] = X[r, k] / sqrt(mean_k(X[r, :]^2) + eps) *
// gamma[k]
static void rmsnorm_cpu(const std::vector<float>& X,
                        const std::vector<float>& gamma, std::vector<float>& Y,
                        int M, int K, float eps) {
  for (int r = 0; r < M; ++r) {
    double sq = 0.0;
    for (int k = 0; k < K; ++k) {
      double x = X[r * K + k];
      sq += x * x;
    }
    double inv_rms = 1.0 / std::sqrt(sq / K + eps);
    for (int k = 0; k < K; ++k) {
      Y[r * K + k] = static_cast<float>(X[r * K + k] * inv_rms * gamma[k]);
    }
  }
}

// Runs `launch` (warmup + timed iterations), copies Y back and compares it to
// the CPU reference.
template <typename Launch>
static void run_and_check(const char* name, Launch launch, float* d_Y,
                          const std::vector<float>& h_ref, int M, int K) {
  std::vector<float> h_Y(h_ref.size());

  // Poison output so unwritten elements show up as mismatches.
  CUDA_CHECK(cudaMemset(d_Y, 0xFF, h_Y.size() * sizeof(float)));

  // Warmup (its output is the one checked)
  launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));

  // Timed runs
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  const int iters = 20;
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) launch();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  ms /= iters;

  std::printf("=== %s ===\n", name);
  const float atol = 1e-4f, rtol = 1e-4f;
  size_t mismatches = 0;
  double max_abs_err = 0.0;
  for (size_t i = 0; i < h_Y.size(); ++i) {
    double err = std::fabs(static_cast<double>(h_Y[i]) - h_ref[i]);
    if (!(err <= max_abs_err)) max_abs_err = err;  // also catches NaN
    if (!(err <= atol + rtol * std::fabs(h_ref[i]))) {
      if (mismatches < 10) {
        std::printf("Mismatch at [%zu, %zu]: gpu=%f ref=%f\n", i / K, i % K,
                    h_Y[i], h_ref[i]);
      }
      ++mismatches;
    }
  }

  // Bytes moved: read X once + write Y once (gamma negligible / cached).
  double bytes = 2.0 * static_cast<double>(M) * K * sizeof(float);
  std::printf("M=%d K=%d  time=%.4f ms  BW=%.2f GB/s\n", M, K, ms,
              bytes / (ms * 1e-3) / 1e9);
  std::printf("max_abs_err=%g  mismatches=%zu / %zu  -> %s\n\n", max_abs_err,
              mismatches, h_Y.size(), mismatches == 0 ? "PASS" : "FAIL");

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}

void callKernel() {
  const int M = 1024;
  const int K = 4096;
  const float eps = 1e-6f;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);
  std::uniform_real_distribution<float> dist_g(0.5f, 1.5f);

  std::vector<float> h_X(static_cast<size_t>(M) * K);
  std::vector<float> h_gamma(K);
  std::vector<float> h_ref(static_cast<size_t>(M) * K);
  for (auto& v : h_X) v = dist_x(rng);
  for (auto& v : h_gamma) v = dist_g(rng);

  rmsnorm_cpu(h_X, h_gamma, h_ref, M, K, eps);

  float *d_X, *d_gamma, *d_Y;
  CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Y, h_X.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  // Kernel 1: one thread per row
  {
    dim3 block(1, 32);
    dim3 grid(1, (M + block.y - 1) / block.y);
    run_and_check(
        "rmsnorm_thread_per_row",
        [&] {
          rmsnorm_thread_per_row<<<grid, block>>>(d_X, d_gamma, d_Y, M, K,
                                                  eps);
        },
        d_Y, h_ref, M, K);
  }

  // Kernel 2: one warp per row
  {
    dim3 block(32);
    dim3 grid(1, M);
    run_and_check(
        "rmsnorm_warp_per_row",
        [&] {
          rmsnorm_warp_per_row<<<grid, block>>>(d_X, d_gamma, d_Y, M, K, eps);
        },
        d_Y, h_ref, M, K);
  }

  CUDA_CHECK(cudaFree(d_X));
  CUDA_CHECK(cudaFree(d_gamma));
  CUDA_CHECK(cudaFree(d_Y));
}
