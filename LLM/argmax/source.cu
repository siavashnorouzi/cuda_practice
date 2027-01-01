#include <math_constants.h>

#include <cstdio>
#include <cstdlib>
#include <iterator>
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

constexpr int threads_per_warp = 32;

__global__ void argmax_shmem(const float* __restrict__ logits,
                             int* __restrict__ output, int vocab_size) {
  // logits: 1 * V
  // output: 1
  // vocab size: scalar
  const int tid = threadIdx.x;

  __shared__ float max[threads_per_warp];
  __shared__ int argmax_idx[threads_per_warp];

  max[tid] = -CUDART_INF_F;
  argmax_idx[tid] = 0;

  for (int i = 0; i < vocab_size;
       i += threads_per_warp /* * warps_per_block = 1*/) {
    if (tid + i < vocab_size) {
      if (logits[tid + i] > max[tid]) {
        max[tid] = logits[tid + i];
        argmax_idx[tid] = tid + i;
      }
    }
  }

  __syncthreads();

  int argmax_result = 0;

  if (tid == 0) {
    float result = -CUDART_INF_F;
    for (int i = 0; i < threads_per_warp; ++i) {
      if (max[i] > result ||
          (max[i] == result && argmax_result > argmax_idx[i])) {
        result = max[i];
        argmax_result = argmax_idx[i];
      }
    }
    *output = argmax_result;
  }
}

__global__ void argmax_local(const float* __restrict__ logits,
                             int* __restrict__ output, int vocab_size) {
  // logits: 1 * V
  // output: 1
  // vocab size: scalar
  const int tid = threadIdx.x;

  float local_max = -CUDART_INF_F;
  int local_argmax_idx = 0;

  __shared__ float max[threads_per_warp];
  __shared__ int argmax_idx[threads_per_warp];

  for (int i = 0; i < vocab_size;
       i += threads_per_warp /* * warps_per_block = 1*/) {
    if (tid + i < vocab_size) {
      if (logits[tid + i] > local_max) {
        local_max = logits[tid + i];
        local_argmax_idx = tid + i;
      }
    }
  }

  max[tid] = local_max;
  argmax_idx[tid] = local_argmax_idx;

  __syncthreads();

  int argmax_result = 0;

  if (tid == 0) {
    float result = -CUDART_INF_F;
    for (int i = 0; i < threads_per_warp; ++i) {
      if (max[i] > result ||
          (max[i] == result && argmax_result > argmax_idx[i])) {
        result = max[i];
        argmax_result = argmax_idx[i];
      }
    }
    *output = argmax_result;
  }
}

constexpr int warps_per_block = 4;

__global__ void argmax_multiple_warps_one_block(
    const float* __restrict__ logits, int* __restrict__ output,
    int vocab_size) {
  // logits: 1 * V
  // output: 1
  // vocab size: scalar
  const int lane = threadIdx.x % threads_per_warp;
  const int warp_id = threadIdx.x / threads_per_warp;

  float local_max = -CUDART_INF_F;
  int local_argmax_idx = 0;
  float warp_max = -CUDART_INF_F;
  int warp_argmax_idx = 0;

  __shared__ float max[warps_per_block];
  __shared__ int argmax_idx[warps_per_block];

  for (int i = 0; i < vocab_size; i += threads_per_warp * warps_per_block) {
    const int global_lane_idx = warp_id * threads_per_warp + lane + i;
    if (global_lane_idx < vocab_size) {
      if (logits[global_lane_idx] > local_max) {
        local_max = logits[global_lane_idx];
        local_argmax_idx = global_lane_idx;
      }
    }
  }

  for (int offset = threads_per_warp / 2; offset > 0; offset /= 2) {
    warp_max = __shfl_down_sync(0xffffffff, local_max, offset);
    warp_argmax_idx = __shfl_down_sync(0xffffffff, local_argmax_idx, offset);

    if (warp_max > local_max ||
        (warp_max == local_max && warp_argmax_idx < local_argmax_idx)) {
      local_max = warp_max;
      local_argmax_idx = warp_argmax_idx;
    }
  }

  if (lane == 0) {
    max[warp_id] = local_max;
    argmax_idx[warp_id] = local_argmax_idx;
  }

  __syncthreads();

  int argmax_result = 0;

  if (warp_id == 0 && lane == 0) {
    float result = -CUDART_INF_F;
    for (int i = 0; i < warps_per_block; ++i) {
      if (max[i] > result ||
          (max[i] == result && argmax_result > argmax_idx[i])) {
        result = max[i];
        argmax_result = argmax_idx[i];
      }
    }
    *output = argmax_result;
  }
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct LaunchConfig {
  dim3 grid;
  dim3 block;
};

static LaunchConfig launch_config(int vocab_size) {
  dim3 block(32);
  dim3 grid(1, 1);
  return {grid, block};
}

static LaunchConfig launch_config_multiple_warps_one_block(int vocab_size) {
  // TODO: fill in
  dim3 block(warps_per_block * threads_per_warp);
  dim3 grid(1, 1);
  return {grid, block};
}

// A kernel under test, paired with the function that picks its launch config.
struct KernelUnderTest {
  const char* name;
  void (*kernel)(const float*, int*, int);
  LaunchConfig (*config)(int vocab_size);
};

static int argmax_cpu(const std::vector<float>& logits, int vocab_size) {
  int best = 0;
  for (int i = 1; i < vocab_size; ++i) {
    if (logits[i] > logits[best]) best = i;
  }
  return best;
}

// Runs one vocab size of one kernel, with the max placed at several positions,
// and compares each result to the CPU reference.
static bool run_case(const KernelUnderTest& k, int vocab_size) {
  std::printf("=== %s: vocab_size=%d ===\n", k.name, vocab_size);

  const LaunchConfig cfg = k.config(vocab_size);
  std::printf("grid=(%u, %u, %u) block=(%u, %u, %u)\n", cfg.grid.x, cfg.grid.y,
              cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z);
  if (cfg.grid.x == 0 || cfg.block.x == 0) {
    std::printf("launch config is not filled in  -> FAIL\n\n");
    return false;
  }

  // Guard logits past vocab_size are larger than any real one, so reading them
  // gives a wrong index. Guard ints past output[0] catch out-of-bounds writes.
  constexpr int GUARD = 1024;
  const size_t total = static_cast<size_t>(vocab_size) + GUARD;
  const size_t logits_bytes = total * sizeof(float);
  const size_t out_bytes = (1 + GUARD) * sizeof(int);

  // All logits are negative, so a running max that starts at 0 fails.
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-20.0f, -1.0f);
  std::vector<float> h_base(total, 100.0f);
  for (int i = 0; i < vocab_size; ++i) h_base[i] = dist(rng);

  float* d_logits;
  int* d_out;
  CUDA_CHECK(cudaMalloc(&d_logits, logits_bytes));
  CUDA_CHECK(cudaMalloc(&d_out, out_bytes));

  auto launch = [&] {
    k.kernel<<<cfg.grid, cfg.block>>>(d_logits, d_out, vocab_size);
  };

  // The first launch also serves as the warmup for the timed runs.
  const int positions[] = {0, vocab_size / 3, vocab_size / 2, vocab_size - 1};
  int failures = 0;
  for (int pos : positions) {
    std::vector<float> h_logits = h_base;
    h_logits[pos] = -0.5f;  // unique max
    const int ref = argmax_cpu(h_logits, vocab_size);

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), logits_bytes,
                          cudaMemcpyHostToDevice));
    // Poison with -1 so an unwritten output shows up as a mismatch.
    CUDA_CHECK(cudaMemset(d_out, 0xFF, out_bytes));

    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_out(1 + GUARD);
    CUDA_CHECK(
        cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

    bool ok = true;
    if (h_out[0] != ref) {
      std::printf("Mismatch: gpu=%d ref=%d\n", h_out[0], ref);
      ok = false;
    }
    for (int i = 1; i <= GUARD; ++i) {
      if (h_out[i] != -1) {
        std::printf("Out-of-bounds write at output[%d]: %d\n", i, h_out[i]);
        ok = false;
        break;
      }
    }
    if (!ok) ++failures;
  }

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

  // Bytes moved: read each logit once (the single output is negligible).
  std::printf("time=%.4f ms  BW=%.2f GB/s\n", ms,
              1.0 * vocab_size * sizeof(float) / (ms * 1e-3) / 1e9);
  std::printf("failures=%d / %zu  -> %s\n\n", failures, std::size(positions),
              failures == 0 ? "PASS" : "FAIL");

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_out));
  return failures == 0;
}

void callKernel() {
  const KernelUnderTest kernels[] = {
      {"argmax_shmem", argmax_shmem, launch_config},
      {"argmax_local", argmax_local, launch_config},
      {"argmax_multiple_warps_one_block", argmax_multiple_warps_one_block,
       launch_config_multiple_warps_one_block},
  };

  bool ok = true;
  for (const auto& k : kernels) {
    ok &= run_case(k, 1);
    ok &= run_case(k, 20);    // smaller than a warp
    ok &= run_case(k, 1000);  // not a multiple of 32
    ok &= run_case(k, 4096);
    ok &= run_case(k, 151936);  // same vocab size as embedding_lookup
  }
  std::printf("%s\n", ok ? "ALL PASS" : "SOME CASES FAILED");
}
