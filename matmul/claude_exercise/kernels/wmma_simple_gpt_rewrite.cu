// Minimal pedagogical FP16 WMMA GEMM:
//
//   C[M, N] = A[M, K] * B[K, N]
//
// Assumptions:
//   - A, B, and C are row-major
//   - M and N are multiples of 32
//   - K is a multiple of 16
//   - FP16 inputs, FP32 accumulation, FP16 output
//   - alpha = 1, beta = 0

#include "gemm_harness.h"
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>

#include <cassert>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

// Use a 2×2 arrangement of warps.
constexpr int BLOCK_M = 2 * WMMA_M;  // 32
constexpr int BLOCK_N = 2 * WMMA_N;  // 32
constexpr int BLOCK_K = WMMA_K;      // 16

constexpr int WARPS_M = BLOCK_M / WMMA_M;  // 2
constexpr int WARPS_N = BLOCK_N / WMMA_N;  // 2

constexpr int NUM_WARPS = WARPS_M * WARPS_N;  // 4
constexpr int WARP_SIZE = 32;
constexpr int THREADS   = NUM_WARPS * WARP_SIZE;  // 128

__global__ __launch_bounds__(THREADS)
void wmma_gemm_kernel(
    int N,
    int K,
    const half* __restrict__ A,
    const half* __restrict__ B,
    half* __restrict__ C) {

  // A block needs these tiles for one K iteration:
  //
  //     As: 32×16
  //     Bs: 16×32
  //
  // Their product contributes to a 32×32 tile of C.
  __shared__ half As[BLOCK_M][BLOCK_K];
  __shared__ half Bs[BLOCK_K][BLOCK_N];

  // WMMA accumulates into float, but C is half.
  // First store fragments here, then convert to half.
  __shared__ float Cs[BLOCK_M][BLOCK_N];

  const int tid    = threadIdx.x;
  const int warpId = tid / WARP_SIZE;

  // Arrange the four warps as:
  //
  //        warpCol
  //          0       1
  //       +-------+-------+
  // row 0 | warp0 | warp1 |
  //       +-------+-------+
  // row 1 | warp2 | warp3 |
  //       +-------+-------+
  const int warpTileRow = warpId / WARPS_N;
  const int warpTileCol = warpId % WARPS_N;

  // Top-left coordinate of the block's 32×32 C tile.
  const int blockRow = blockIdx.y * BLOCK_M;
  const int blockCol = blockIdx.x * BLOCK_N;

  // Every warp owns one distributed 16×16 accumulator.
  wmma::fragment<
      wmma::accumulator,
      WMMA_M,
      WMMA_N,
      WMMA_K,
      float>
      accumulator;

  wmma::fill_fragment(accumulator, 0.0f);

  // Process the K dimension in chunks of 16.
  for (int k0 = 0; k0 < K; k0 += BLOCK_K) {

    // ------------------------------------------------------------
    // 1. Cooperatively load a 32×16 tile of A.
    // ------------------------------------------------------------

    for (int index = tid;
         index < BLOCK_M * BLOCK_K;
         index += THREADS) {

      const int row = index / BLOCK_K;
      const int col = index % BLOCK_K;

      const int globalRow = blockRow + row;
      const int globalCol = k0 + col;

      As[row][col] =
          A[static_cast<int64_t>(globalRow) * K + globalCol];
    }

    // ------------------------------------------------------------
    // 2. Cooperatively load a 16×32 tile of B.
    // ------------------------------------------------------------

    for (int index = tid;
         index < BLOCK_K * BLOCK_N;
         index += THREADS) {

      const int row = index / BLOCK_N;
      const int col = index % BLOCK_N;

      const int globalRow = k0 + row;
      const int globalCol = blockCol + col;

      Bs[row][col] =
          B[static_cast<int64_t>(globalRow) * N + globalCol];
    }

    // No warp may consume As or Bs until the whole block has loaded them.
    __syncthreads();

    // ------------------------------------------------------------
    // 3. Each warp selects one 16×16 A tile and one 16×16 B tile.
    // ------------------------------------------------------------

    wmma::fragment<
        wmma::matrix_a,
        WMMA_M,
        WMMA_N,
        WMMA_K,
        half,
        wmma::row_major>
        aFragment;

    wmma::fragment<
        wmma::matrix_b,
        WMMA_M,
        WMMA_N,
        WMMA_K,
        half,
        wmma::row_major>
        bFragment;

    const int warpRowOffset = warpTileRow * WMMA_M;
    const int warpColOffset = warpTileCol * WMMA_N;

    // A fragment:
    //
    //   Warps 0 and 1 use As rows 0–15.
    //   Warps 2 and 3 use As rows 16–31.
    wmma::load_matrix_sync(
        aFragment,
        &As[warpRowOffset][0],
        BLOCK_K);

    // B fragment:
    //
    //   Warps 0 and 2 use Bs columns 0–15.
    //   Warps 1 and 3 use Bs columns 16–31.
    wmma::load_matrix_sync(
        bFragment,
        &Bs[0][warpColOffset],
        BLOCK_N);

    // Warp-wide operation:
    //
    // accumulator = aFragment × bFragment + accumulator
    wmma::mma_sync(
        accumulator,
        aFragment,
        bFragment,
        accumulator);

    // The next iteration will overwrite As and Bs.
    // Ensure every warp has finished consuming the current tiles first.
    __syncthreads();
  }

  // ------------------------------------------------------------
  // 4. Store each warp's 16×16 accumulator into its quadrant.
  // ------------------------------------------------------------

  const int warpRowOffset = warpTileRow * WMMA_M;
  const int warpColOffset = warpTileCol * WMMA_N;

  wmma::store_matrix_sync(
      &Cs[warpRowOffset][warpColOffset],
      accumulator,
      BLOCK_N,
      wmma::mem_row_major);

  // Ensure the complete 32×32 float tile is available.
  __syncthreads();

  // ------------------------------------------------------------
  // 5. Cooperatively convert float results to half and write C.
  // ------------------------------------------------------------

  for (int index = tid;
       index < BLOCK_M * BLOCK_N;
       index += THREADS) {

    const int row = index / BLOCK_N;
    const int col = index % BLOCK_N;

    const int globalRow = blockRow + row;
    const int globalCol = blockCol + col;

    C[static_cast<int64_t>(globalRow) * N + globalCol] =
        __float2half_rn(Cs[row][col]);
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
    cudaStream_t stream = nullptr) {

  assert(M % BLOCK_M == 0);
  assert(N % BLOCK_N == 0);
  assert(K % BLOCK_K == 0);

  const dim3 block(THREADS);
  const dim3 grid(
      N / BLOCK_N,
      M / BLOCK_M);

  wmma_gemm_kernel<<<grid, block, 0, stream>>>(
      N,
      K,
      A,
      B,
      C);
}

const bool _registered = register_kernel({"wmma_simple_gpt_rewrite", launch});

}  // namespace