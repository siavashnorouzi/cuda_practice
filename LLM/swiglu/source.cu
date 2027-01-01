#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "source.h"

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
output[i] = SiLU(gate[i]) * up[i],  SiLU(x) = x * sigmoid(x) = x / (1 + e^-x)

EXAMPLE:
gate   = {0.0, 1.0,    -1.0,    2.0};
up     = {5.0, 2.0,     2.0,    0.5};

output = {0.0, 1.4621, -0.5379, 0.8808};
*/

__global__ void swiglu(const float* __restrict__ gate,
                       const float* __restrict__ up, float* __restrict__ output,
                       int N) {
  // A (gate projection output)
  // B (up projection output)
  // Y (intermediate activation)
  const int row = blockDim.x * blockIdx.x +
                  threadIdx.x;  // Going with x direction as y is limited to 65k
                                // but x is 2^31 - 1
  if (row >= N) return;
  const float row_gate = gate[row];
  output[row] =
      row_gate * (__fdividef(1.0f, 1.0f + __expf(-row_gate))) * up[row];
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct LaunchConfig {
  dim3 grid;
  dim3 block;
};

static LaunchConfig launch_config(int N) {
  dim3 block(128);
  dim3 grid((N + block.x - 1) / block.x, 1);
  return {grid, block};
}

static void swiglu_cpu(const std::vector<float>& gate,
                       const std::vector<float>& up, std::vector<float>& output,
                       int N) {
  for (int i = 0; i < N; ++i) {
    const double g = gate[i];
    output[i] = static_cast<float>(g / (1.0 + std::exp(-g)) * up[i]);
  }
}

// Runs one case and compares it to the CPU reference.
static bool run_case(int N) {
  std::printf("=== swiglu: N=%d ===\n", N);

  const LaunchConfig cfg = launch_config(N);
  std::printf("grid=(%u, %u, %u) block=(%u, %u, %u)\n", cfg.grid.x, cfg.grid.y,
              cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z);
  if (cfg.grid.x == 0 || cfg.block.x == 0) {
    std::printf("launch_config() is not filled in  -> FAIL\n\n");
    return false;
  }

  // Guard elements past N catch out-of-bounds writes.
  constexpr int GUARD = 1024;
  const size_t total = static_cast<size_t>(N) + GUARD;
  const size_t bytes = total * sizeof(float);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist_gate(-10.0f, 10.0f);
  std::uniform_real_distribution<float> dist_up(-2.0f, 2.0f);
  std::vector<float> h_gate(total), h_up(total), h_out(total), h_ref(N);
  for (auto& v : h_gate) v = dist_gate(rng);
  for (auto& v : h_up) v = dist_up(rng);

  // e^100 overflows a float, so these catch forms that turn into inf / inf.
  if (N >= 3) {
    h_gate[0] = 100.0f;
    h_gate[1] = -100.0f;
    h_gate[2] = 0.0f;
  }

  swiglu_cpu(h_gate, h_up, h_ref, N);

  float *d_gate, *d_up, *d_out;
  CUDA_CHECK(cudaMalloc(&d_gate, bytes));
  CUDA_CHECK(cudaMalloc(&d_up, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_gate, h_gate.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), bytes, cudaMemcpyHostToDevice));
  // Poison with NaN so unwritten elements show up as mismatches.
  CUDA_CHECK(cudaMemset(d_out, 0xFF, bytes));

  auto launch = [&] {
    swiglu<<<cfg.grid, cfg.block>>>(d_gate, d_up, d_out, N);
  };

  // Warmup (its output is the one checked)
  launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));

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

  // expf is not correctly rounded, so compare with a tolerance.
  const float atol = 1e-6f, rtol = 1e-5f;
  size_t mismatches = 0;
  for (int i = 0; i < N; ++i) {
    const float err = std::fabs(h_out[i] - h_ref[i]);
    if (!(err <= atol + rtol * std::fabs(h_ref[i]))) {  // also catches NaN
      if (mismatches < 10) {
        std::printf("Mismatch at [%d]: gate=%f up=%f gpu=%f ref=%f\n", i,
                    h_gate[i], h_up[i], h_out[i], h_ref[i]);
      }
      ++mismatches;
    }
  }

  // The guard must keep its poison, bit for bit.
  size_t oob_writes = 0;
  for (size_t i = N; i < total; ++i) {
    unsigned int bits;
    std::memcpy(&bits, &h_out[i], sizeof(bits));
    if (bits != 0xFFFFFFFFu) {
      if (oob_writes == 0) {
        std::printf("Out-of-bounds write at output[%zu]: %f\n", i, h_out[i]);
      }
      ++oob_writes;
    }
  }

  const bool ok = mismatches == 0 && oob_writes == 0;

  // Bytes moved per element: read gate + read up + write output.
  std::printf("time=%.4f ms  BW=%.2f GB/s\n", ms,
              3.0 * N * sizeof(float) / (ms * 1e-3) / 1e9);
  std::printf("mismatches=%zu / %d  oob_writes=%zu  -> %s\n\n", mismatches, N,
              oob_writes, ok ? "PASS" : "FAIL");

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_gate));
  CUDA_CHECK(cudaFree(d_up));
  CUDA_CHECK(cudaFree(d_out));
  return ok;
}

void callKernel() {
  bool ok = true;
  ok &= run_case(1);
  ok &= run_case(1000);          // not a power of 2
  ok &= run_case(11008);         // decode: 1 token x 11008 FFN hidden
  ok &= run_case(2048 * 11008);  // prefill: 2048 tokens x 11008 FFN hidden
  ok &= run_case(2048 * 11008 + 1);
  std::printf("%s\n", ok ? "ALL PASS" : "SOME CASES FAILED");
}
