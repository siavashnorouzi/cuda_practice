// hgemm_wmma_simple.cu
// Minimal WMMA stage: identical block tiling to M1, ONE accumulator fragment
// per warp. The only new idea vs. M1 is that the unit of ownership is a WARP.
//
// Block tile shrunk to 32x32 so that one 16x16 fragment per warp tiles it
// exactly: (32/16) * (32/16) = 4 warps = 128 threads. Arithmetic intensity is
// poor at this size and it may NOT beat M1 -- that is expected. The job of this
// stage is correctness + getting tensor cores firing. Warp tiling (multiple
// fragments per warp, block tile back up to 128x128) is the NEXT stage.
//
// alpha/beta are not applied yet: this stage handles alpha=1, beta=0 only.

#include "gemm_harness.h"

#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int BM = 32;
constexpr int BN = 32;
constexpr int BK = 16;  // == WMMA_K, so one k-slab is exactly one mma depth

constexpr int WM = 16;  // WMMA fragment shape (fixed by the API for fp16->fp32)
constexpr int WN = 16;
constexpr int WK = 16;

constexpr int WARP_ROWS = BM / WM;                    // 2
constexpr int WARP_COLS = BN / WN;                    // 2
constexpr int WARPS     = WARP_ROWS * WARP_COLS;      // 4
constexpr int THREADS   = WARPS * 32;                 // 128

static_assert(BK == WK, "one k-slab must equal one mma depth in this stage");
static_assert(BM % WM == 0 && BN % WN == 0,
              "block tile must be an exact grid of 16x16 fragments");

__global__ __launch_bounds__(THREADS) void hgemm_wmma_simple(
    int M, int N, int K,
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C) {

  __shared__ __half As[BM][BK];   // natural layout; load_matrix_sync takes an ldm
  __shared__ __half Bs[BK][BN];
  __shared__ float  Cs[BM][BN];   // float scratch for the epilogue

  // COMPUTE mapping: which 16x16 fragment of C this WARP owns.
  const int warpId  = threadIdx.x / 32;
  const int warpRow = warpId / WARP_COLS;   // [0, WARP_ROWS)
  const int warpCol = warpId % WARP_COLS;   // [0, WARP_COLS)

  const int rowBase = blockIdx.y * BM;
  const int colBase = blockIdx.x * BN;

  wmma::fragment<wmma::accumulator, WM, WN, WK, float> acc;
  wmma::fill_fragment(acc, 0.0f);

  for (int k0 = 0; k0 < K; k0 += BK) {
    // LOAD mapping: threads cooperate to fill the slabs. Unrelated to warpRow/Col.
    for (int i = threadIdx.x; i < BM * BK; i += THREADS) {
      int r = i / BK, c = i % BK;
      As[r][c] = A[(int64_t)(rowBase + r) * K + k0 + c];
    }
    for (int i = threadIdx.x; i < BK * BN; i += THREADS) {
      int r = i / BN, c = i % BN;
      Bs[r][c] = B[(int64_t)(k0 + r) * N + colBase + c];
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, WM, WN, WK, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, WM, WN, WK, __half, wmma::row_major> b;
    wmma::load_matrix_sync(a, &As[warpRow * WM][0], BK);
    wmma::load_matrix_sync(b, &Bs[0][warpCol * WN], BN);
    wmma::mma_sync(acc, a, b, acc);   // one rank-16 update; replaces M1's k-loop

    __syncthreads();
  }

  // ---- Epilogue: fragment -> float scratch -> convert -> global.
  // A fragment's lane->element mapping is unspecified, so the output
  // coordinates cannot be hand-written; store_matrix_sync is mandatory.
  wmma::store_matrix_sync(&Cs[warpRow * WM][warpCol * WN], acc, BN,
                          wmma::mem_row_major);
  __syncthreads();

  for (int i = threadIdx.x; i < BM * BN; i += THREADS) {
    int r = i / BN, c = i % BN;
    C[(int64_t)(rowBase + r) * N + colBase + c] = __float2half(Cs[r][c]);
  }
}

void launch(const half* A, const half* B, half* C,
            int M, int N, int K, float alpha, float beta,
            cudaStream_t stream) {
  assert(M % BM == 0 && N % BN == 0 && K % BK == 0);
  assert(alpha == 1.0f && beta == 0.0f);  // this stage ignores alpha/beta

  dim3 grid(N / BN, M / BM);
  hgemm_wmma_simple<<<grid, THREADS, 0, stream>>>(M, N, K, A, B, C);
}

const bool _registered = register_kernel({"wmma_simple", launch});

}  // namespace