#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "source.cuh"

#define CUDA_CHECK(call)                                               \
  do {                                                                 \
    cudaError_t err__ = (call);                                        \
    if (err__ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, \
              __LINE__, cudaGetErrorString(err__));                    \
      exit(EXIT_FAILURE);                                              \
    }                                                                  \
  } while (0)

/*
EXAMPLE:
residual = {1.0, 2.0, 3.0, 4.0};
input    = {0.5, 1.5, 2.5, 3.5};

residual = {1.5, 3.5, 5.5, 7.5};
*/

__global__ void residual_add(
    float* __restrict__ residual,
    const float* __restrict__ input,
    int n)
{
  const int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= n) return;

  residual[idx] += input[idx];
}

struct LaunchConfig {
  dim3 grid;
  dim3 block;
};

static LaunchConfig launch_config(int n) {
  dim3 block(256);
  dim3 grid((n + block.x - 1) / block.x, 1);
  return {grid, block};
}

static void residual_add_cpu(std::vector<float>& residual,
                             const std::vector<float>& input) {
  for (size_t i = 0; i < residual.size(); ++i) residual[i] += input[i];
}

// Runs one case and compares it to the CPU reference.
static bool run_case(int n) {
  std::printf("=== residual_add: n=%d ===\n", n);

  const LaunchConfig cfg = launch_config(n);
  std::printf("grid=(%u, %u, %u) block=(%u, %u, %u)\n", cfg.grid.x, cfg.grid.y,
              cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z);
  if (cfg.grid.x == 0 || cfg.block.x == 0) {
    std::printf("launch_config() is not filled in  -> FAIL\n\n");
    return false;
  }

  // Guard elements past n catch out-of-bounds writes.
  constexpr int GUARD = 1024;
  const size_t total = static_cast<size_t>(n) + GUARD;
  const size_t bytes = total * sizeof(float);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> h_residual(total), h_input(total), h_out(total);
  for (auto& v : h_residual) v = dist(rng);
  for (auto& v : h_input) v = dist(rng);

  std::vector<float> h_ref(h_residual.begin(), h_residual.begin() + n);
  residual_add_cpu(h_ref, h_input);
  // The guard must keep its original values.
  h_ref.insert(h_ref.end(), h_residual.begin() + n, h_residual.end());

  float *d_residual, *d_input;
  CUDA_CHECK(cudaMalloc(&d_residual, bytes));
  CUDA_CHECK(cudaMalloc(&d_input, bytes));
  CUDA_CHECK(
      cudaMemcpy(d_residual, h_residual.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(d_input, h_input.data(), bytes, cudaMemcpyHostToDevice));

  auto launch = [&] {
    residual_add<<<cfg.grid, cfg.block>>>(d_residual, d_input, n);
  };

  // Warmup. The kernel updates residual in place, so the output is copied back
  // here, before the timed runs accumulate on top of it.
  launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(
      cudaMemcpy(h_out.data(), d_residual, bytes, cudaMemcpyDeviceToHost));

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

  // A single IEEE add is correctly rounded, so the match must be bit for bit.
  size_t mismatches = 0;
  for (size_t i = 0; i < total; ++i) {
    if (std::memcmp(&h_out[i], &h_ref[i], sizeof(float)) != 0) {
      if (mismatches < 10) {
        std::printf("Mismatch at [%zu]%s: gpu=%f ref=%f\n", i,
                    i >= static_cast<size_t>(n) ? " (out of bounds)" : "",
                    h_out[i], h_ref[i]);
      }
      ++mismatches;
    }
  }

  // Bytes moved per element: read residual + read input + write residual.
  std::printf("time=%.4f ms  BW=%.2f GB/s\n", ms,
              3.0 * n * sizeof(float) / (ms * 1e-3) / 1e9);
  std::printf("mismatches=%zu / %zu  -> %s\n\n", mismatches, total,
              mismatches == 0 ? "PASS" : "FAIL");

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_residual));
  CUDA_CHECK(cudaFree(d_input));
  return mismatches == 0;
}

void callKernel() {
  bool ok = true;
  ok &= run_case(1);
  ok &= run_case(1000);         // not a power of 2
  ok &= run_case(4096);         // decode: 1 token x 4096 hidden
  ok &= run_case(2048 * 4096);  // prefill: 2048 tokens x 4096 hidden
  ok &= run_case(2048 * 4096 + 1);
  std::printf("%s\n", ok ? "ALL PASS" : "SOME CASES FAILED");
}
