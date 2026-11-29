// hgemm_wmma_simple.cu

#include "gemm_harness.h"

#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>

using namespace nvcuda;

namespace {

// This teaching stage uses:
//   - one 32x32 output tile per block
//   - one 16x16x16 WMMA operation per warp
constexpr int BLOCK_TILE = 32;
constexpr int MMA_TILE   = 16;
constexpr int WARP_SIZE  = 32;

constexpr int WARPS_PER_DIM = BLOCK_TILE / MMA_TILE;       // 2
constexpr int NUM_WARPS     = WARPS_PER_DIM * WARPS_PER_DIM; // 4
constexpr int THREADS       = NUM_WARPS * WARP_SIZE;       // 128

static_assert(BLOCK_TILE % MMA_TILE == 0);

__global__ __launch_bounds__(THREADS)
void hgemm_wmma_simple(
    int N,
    int K,
    const half* __restrict__ A,
    const half* __restrict__ B,
    half* __restrict__ C) {

  __shared__ half  As[BLOCK_TILE][MMA_TILE];
  __shared__ half  Bs[MMA_TILE][BLOCK_TILE];
  __shared__ float Cs[BLOCK_TILE][BLOCK_TILE];

  const int tid    = threadIdx.x;
  const int warpId = tid / WARP_SIZE;

  // Top-left corner of this warp's 16x16 output tile.
  const int warpRow = (warpId / WARPS_PER_DIM) * MMA_TILE;
  const int warpCol = (warpId % WARPS_PER_DIM) * MMA_TILE;

  // Top-left corner of this block's 32x32 output tile.
  const int blockRow = blockIdx.y * BLOCK_TILE;
  const int blockCol = blockIdx.x * BLOCK_TILE;

  wmma::fragment<
      wmma::accumulator,
      MMA_TILE, MMA_TILE, MMA_TILE,
      float>
      acc;

  wmma::fill_fragment(acc, 0.0f);

  for (int k0 = 0; k0 < K; k0 += MMA_TILE) {

    // All block threads cooperatively load the 32x16 A tile.
    for (int i = tid; i < BLOCK_TILE * MMA_TILE; i += THREADS) {
      const int row = i / MMA_TILE;
      const int col = i % MMA_TILE;

      As[row][col] =
          A[static_cast<int64_t>(blockRow + row) * K + k0 + col];
    }

    // All block threads cooperatively load the 16x32 B tile.
    for (int i = tid; i < MMA_TILE * BLOCK_TILE; i += THREADS) {
      const int row = i / BLOCK_TILE;
      const int col = i % BLOCK_TILE;

      Bs[row][col] =
          B[static_cast<int64_t>(k0 + row) * N + blockCol + col];
    }

    __syncthreads();

    // Each warp loads the pieces needed for its own 16x16 C tile.
    wmma::fragment<
        wmma::matrix_a,
        MMA_TILE, MMA_TILE, MMA_TILE,
        half,
        wmma::row_major>
        aFrag;

    wmma::fragment<
        wmma::matrix_b,
        MMA_TILE, MMA_TILE, MMA_TILE,
        half,
        wmma::row_major>
        bFrag;

    wmma::load_matrix_sync(
        aFrag,
        &As[warpRow][0],
        MMA_TILE);

    wmma::load_matrix_sync(
        bFrag,
        &Bs[0][warpCol],
        BLOCK_TILE);

    wmma::mma_sync(acc, aFrag, bFrag, acc);

    // Prevent a fast warp from overwriting As/Bs while another warp
    // is still consuming the current tiles.
    __syncthreads();
  }

  // WMMA fragment element-to-lane mapping is unspecified, so WMMA must
  // perform the first store.
  wmma::store_matrix_sync(
      &Cs[warpRow][warpCol],
      acc,
      BLOCK_TILE,
      wmma::mem_row_major);

  __syncthreads();

  // Cooperatively convert the complete 32x32 float tile to half.
  for (int i = tid; i < BLOCK_TILE * BLOCK_TILE; i += THREADS) {
    const int row = i / BLOCK_TILE;
    const int col = i % BLOCK_TILE;

    C[static_cast<int64_t>(blockRow + row) * N + blockCol + col] =
        __float2half(Cs[row][col]);
  }
}

void launch(
    const half* A,
    const half* B,
    half* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    cudaStream_t stream) {

  assert(M % BLOCK_TILE == 0);
  assert(N % BLOCK_TILE == 0);
  assert(K % MMA_TILE == 0);
  assert(alpha == 1.0f && beta == 0.0f);

  const dim3 grid(N / BLOCK_TILE, M / BLOCK_TILE);

  // M is only needed to calculate the grid; the kernel itself does not use it.
  hgemm_wmma_simple<<<grid, THREADS, 0, stream>>>(N, K, A, B, C);
}

const bool _registered = register_kernel({"wmma_simple_gpt", launch});

}  // namespace