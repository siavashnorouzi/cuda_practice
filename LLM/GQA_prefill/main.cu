// Single-head scaled dot-product attention with row-major float inputs.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                               \
  do {                                                                 \
    cudaError_t err__ = (call);                                        \
    if (err__ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, \
              __LINE__, cudaGetErrorString(err__));                    \
      exit(EXIT_FAILURE);                                              \
    }                                                                  \
  } while (0)

// q:        [n_q_heads][head_dim]        query for the current token (already
// RoPE'd) k_cache:  [max_seq][n_kv_heads][head_dim] v_cache:
// [max_seq][n_kv_heads][head_dim] k_new:    [n_kv_heads][head_dim] current
// token's K v_new:    [n_kv_heads][head_dim]       current token's V pos:
// tokens already in the cache; write k_new/v_new at index pos out:
// [n_q_heads][head_dim]

constexpr int N = 4096;
constexpr int D = 128;
constexpr int H_Q = 32;
constexpr int H_KV = 8;
constexpr int G = H_Q / H_KV;

constexpr int WARP_SIZE = 32;
constexpr int warps_per_block = 1;
constexpr int threads_per_block = WARP_SIZE * warps_per_block;

template <int D>
__global__ void gqa_decode_step(const float* q, float* k_cache, float* v_cache,
                     const float* k_new, const float* v_new, int pos,
                     int n_q_heads, int n_kv_heads, int head_dim, float* out)

{
  const int warp = blockIdx.y;
  const int lane = threadIdx.x;

  float m = -1.0f * INFINITY;  // maximum score seen so far
  float l = 0.0f;              // running sum of normalized exponentials
  float a[D] = {0.0f};         // running weighted-value accumulator
}

int main() { return 0; }