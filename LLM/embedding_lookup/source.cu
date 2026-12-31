
#include <cuda_runtime.h>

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
* EXAMPLE:
embedding_table = {
    {0.1, 0.2, 0.3, 0.4},
    {1.1, 1.2, 1.3, 1.4},
    {2.1, 2.2, 2.3, 2.4},
    {3.1, 3.2, 3.3, 3.4}
};
token_ids = {2, 0, 3};

output = {
    {2.1, 2.2, 2.3, 2.4},
    {0.1, 0.2, 0.3, 0.4},
    {3.1, 3.2, 3.3, 3.4}
};
*/

/*
Requirements
- Row-major storage.
- Support arbitrary hidden sizes.
- Support multiple tokens, even though our initial decoder processes one at a
time.
- Assume valid token IDs.
- Ensure coalesced memory access.
*/

constexpr int HIDDEN_SIZE = 1024;
constexpr int VOCAB_SIZE = 151936;
constexpr int NUM_LAYERS = 28;
constexpr int NUM_Q_HEADS = 16;
constexpr int NUM_KV_HEADS = 8;
constexpr int HEAD_DIM = 128;
constexpr int INTERMEDIATE_SIZE = 3072;

/*
in CPU we would do:
for (i in token_ids) {
  output[i, j] = ET[token_ids[i], j]
}
*/

// Each threads picks up a word(token) from token_ids, translates it to a row
// from embedding_table and writes the entire row to output
__global__ void embedding_lookup_naive(
    const float* __restrict__ embedding_table,
    const int* __restrict__ token_ids, float* __restrict__ output,
    int num_tokens, int hidden_size) {
  // embedding table: VOCAB_SIZE * HIDDEN_SIZE
  // token ids: N
  // output: N * HIDDEN_SIZE

  const int base_row = blockDim.y * blockIdx.y + threadIdx.y;
  if (base_row >= num_tokens) return;

  int token_id = token_ids[base_row];

  for (int i = 0; i < hidden_size; ++i) {
    output[base_row * hidden_size + i] =
        embedding_table[token_id * hidden_size + i];
  }
}

constexpr int threads_per_warp = 32;
constexpr int warps_per_block = 4;

__global__ void embedding_lookup_one_block_with_warps_per_row(
    const float* __restrict__ embedding_table,
    const int* __restrict__ token_ids, float* __restrict__ output,
    int num_tokens, int hidden_size) {
  // embedding table: VOCAB_SIZE * HIDDEN_SIZE
  // token ids: N
  // output: N * HIDDEN_SIZE

  const int base_row = blockDim.y * blockIdx.y + threadIdx.y;
  const int base_col = threadIdx.x;
  if (base_row >= num_tokens) return;

  int token_id = token_ids[base_row];

  for (int i = 0; i < hidden_size; i += threads_per_warp * warps_per_block) {
    if (base_col + i < hidden_size) {
      output[base_row * hidden_size + base_col + i] =
          embedding_table[token_id * hidden_size + base_col + i];
    }
  }
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "source.cuh"

struct LaunchConfig {
  dim3 grid;
  dim3 block;
};

static LaunchConfig launch_config_naive(int num_tokens, int hidden_size) {
  dim3 block(1, 32);
  dim3 grid(1, (num_tokens + block.y - 1) / block.y);
  return {grid, block};
}

static LaunchConfig launch_config_warp_per_row(int num_tokens,
                                               int hidden_size) {
  dim3 block(threads_per_warp * warps_per_block);
  dim3 grid(1, num_tokens);
  return {grid, block};
}

// A kernel under test, paired with the function that picks its launch config.
struct KernelUnderTest {
  const char* name;
  void (*kernel)(const float*, const int*, float*, int, int);
  LaunchConfig (*config)(int num_tokens, int hidden_size);
};

// Reference: output[i, j] = table[token_ids[i], j]
static void embedding_lookup_cpu(const std::vector<float>& table,
                                 const std::vector<int>& token_ids,
                                 std::vector<float>& output, int hidden_size) {
  for (size_t i = 0; i < token_ids.size(); ++i) {
    std::memcpy(&output[i * hidden_size],
                &table[static_cast<size_t>(token_ids[i]) * hidden_size],
                hidden_size * sizeof(float));
  }
}

// Runs one (num_tokens, hidden_size) case of one kernel and compares it to the
// CPU reference.
// The table is reinterpreted as VOCAB_SIZE x hidden_size, so hidden_size must
// be <= HIDDEN_SIZE.
static bool run_case(const KernelUnderTest& k,
                     const std::vector<float>& h_table, const float* d_table,
                     int num_tokens, int hidden_size) {
  const size_t out_elems = static_cast<size_t>(num_tokens) * hidden_size;
  const size_t out_bytes = out_elems * sizeof(float);

  // Random IDs, always covering the first and last vocab rows when they fit.
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> dist(0, VOCAB_SIZE - 1);
  std::vector<int> h_ids(num_tokens);
  for (auto& id : h_ids) id = dist(rng);
  h_ids.back() = VOCAB_SIZE - 1;
  if (num_tokens > 1) h_ids.front() = 0;

  std::vector<float> h_ref(out_elems), h_out(out_elems);
  embedding_lookup_cpu(h_table, h_ids, h_ref, hidden_size);

  int* d_ids;
  float* d_out;
  CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out, out_bytes));
  CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
  // Poison with NaNs so unwritten elements show up as mismatches.
  CUDA_CHECK(cudaMemset(d_out, 0xFF, out_bytes));

  const LaunchConfig cfg = k.config(num_tokens, hidden_size);
  auto launch = [&] {
    k.kernel<<<cfg.grid, cfg.block>>>(d_table, d_ids, d_out, num_tokens,
                                      hidden_size);
  };

  // Warmup (its output is the one checked)
  launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(
      cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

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

  std::printf("=== %s: num_tokens=%d hidden_size=%d ===\n", k.name, num_tokens,
              hidden_size);
  std::printf("grid=(%u, %u, %u) block=(%u, %u, %u)\n", cfg.grid.x, cfg.grid.y,
              cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z);

  // A lookup is a pure copy, so the output must match bit for bit.
  size_t mismatches = 0;
  for (size_t i = 0; i < out_elems; ++i) {
    if (std::memcmp(&h_out[i], &h_ref[i], sizeof(float)) != 0) {
      if (mismatches < 10) {
        std::printf("Mismatch at [%zu, %zu] (token %d): gpu=%f ref=%f\n",
                    i / hidden_size, i % hidden_size, h_ids[i / hidden_size],
                    h_out[i], h_ref[i]);
      }
      ++mismatches;
    }
  }

  // Bytes moved: read each row once + write it once (token IDs negligible).
  std::printf("time=%.4f ms  BW=%.2f GB/s\n", ms,
              2.0 * out_bytes / (ms * 1e-3) / 1e9);
  std::printf("mismatches=%zu / %zu  -> %s\n\n", mismatches, out_elems,
              mismatches == 0 ? "PASS" : "FAIL");

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_ids));
  CUDA_CHECK(cudaFree(d_out));
  return mismatches == 0;
}

void callKernel() {
  // ~620 MB on the host and again on the device.
  std::vector<float> h_table(static_cast<size_t>(VOCAB_SIZE) * HIDDEN_SIZE);
  uint32_t state = 42;
  for (auto& v : h_table) {
    state = state * 1664525u + 1013904223u;  // LCG: much faster than mt19937
    v = static_cast<float>(state >> 8) / (1 << 23) - 1.0f;  // [-1, 1)
  }

  float* d_table;
  CUDA_CHECK(cudaMalloc(&d_table, h_table.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), h_table.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  const KernelUnderTest kernels[] = {
      {"naive", embedding_lookup_naive, launch_config_naive},
      {"embedding_lookup_one_block_with_warps_per_row", embedding_lookup_one_block_with_warps_per_row,
       launch_config_warp_per_row},
  };

  bool ok = true;
  for (const auto& k : kernels) {
    ok &= run_case(k, h_table, d_table, 1, HIDDEN_SIZE);  // decode
    ok &= run_case(k, h_table, d_table, 7, HIDDEN_SIZE);
    ok &= run_case(k, h_table, d_table, 2048, HIDDEN_SIZE);  // prefill
    ok &= run_case(k, h_table, d_table, 100, 1000);          // not a power of 2
  }

  CUDA_CHECK(cudaFree(d_table));
  std::printf("%s\n", ok ? "ALL PASS" : "SOME CASES FAILED");
}
