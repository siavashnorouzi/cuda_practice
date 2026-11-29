// hgemm_smem_regtile.cu
// M1: SIMT GEMM with shared-memory block tiling + per-thread register tiling.
// FP16 inputs, FP32 accumulation, FP16 output. No tensor cores — this is the
// SIMT ceiling reference before WMMA/mma.sync takes over at M2.
//
// C = alpha * A @ B + beta * C, all row-major.
//
// Tiling hierarchy:
//   grid  : (N/BN, M/BM) blocks, each owns a BM x BN tile of C
//   block : stages BM x BK of A and BK x BN of B in SMEM per K-step
//   thread: owns a TM x TN micro-tile of C, accumulators live in registers
//
// Per K-slice, each thread does BK * TM * TN = 1024 FMAs against
// BK * (TM + TN) = 256 SMEM->register loads (all 128-bit vectorized).
//
// Assumptions (assert-guarded in the launcher):
//   M % BM == 0, N % BN == 0, K % BK == 0
//   A, B, C 16-byte aligned; K and N multiples of 8 (128-bit global loads)
// Fine for the benchmark harness sizes (2048/4096/8192); boundary handling
// is deliberately omitted to keep the inner loop clean.

#include "gemm_harness.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>

namespace m1 {

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int THREADS = (BM / TM) * (BN / TN);  // 256

static_assert(THREADS == 256, "load mapping below assumes 256 threads");
static_assert((BM * BK) / 8 == THREADS, "one 8-half vector of A per thread");
static_assert((BK * BN) / 8 == THREADS, "one 8-half vector of B per thread");

__global__ __launch_bounds__(THREADS) void hgemm_smem_regtile(
    int M, int N, int K,
    float alpha,
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float beta,
    __half* __restrict__ C) {
  // A tile stored TRANSPOSED [BK][BM]: makes the per-k access pattern in the
  // compute phase (a column of the logical BM x BK tile) contiguous, so the
  // SMEM->register loads of the A strip can be a single 128-bit read.
  __shared__ __half As[BK][BM];
  __shared__ __half Bs[BK][BN];

  const int tid = threadIdx.x;

  // Thread's micro-tile coordinates inside the block tile.
  const int tr = tid / (BN / TN);  // [0, 16): row of thread grid
  const int tc = tid % (BN / TN);  // [0, 16): col of thread grid

  const int rowBase = blockIdx.y * BM;
  const int colBase = blockIdx.x * BN;

  // --- Global-load mapping: one 8-half (128-bit) vector per thread per tile.
  // A tile is BM x BK = 128 x 16 -> 2 vectors per row, 256 total.
  const int aRow = tid / (BK / 8);        // [0, 128)
  const int aCol = (tid % (BK / 8)) * 8;  // {0, 8}
  // B tile is BK x BN = 16 x 128 -> 16 vectors per row, 256 total.
  const int bRow = tid / (BN / 8);        // [0, 16)
  const int bCol = (tid % (BN / 8)) * 8;  // [0, 120]

  const __half* aPtr = A + (int64_t)(rowBase + aRow) * K + aCol;
  const __half* bPtr = B + (int64_t)bRow * N + colBase + bCol;

  float acc[TM][TN] = {};  // 64 FP32 accumulators, the register tile

  for (int k0 = 0; k0 < K; k0 += BK) {
    // ---- Stage A: 128-bit global load, scattered scalar SMEM stores
    // (the price of the transposed layout; paid once per tile, amortized
    // over the BK-deep compute loop).
    uint4 av = *reinterpret_cast<const uint4*>(aPtr);
    const __half* ah = reinterpret_cast<const __half*>(&av);
#pragma unroll
    for (int i = 0; i < 8; ++i) As[aCol + i][aRow] = ah[i];

    // ---- Stage B: 128-bit global load, 128-bit SMEM store (layout matches).
    *reinterpret_cast<uint4*>(&Bs[bRow][bCol]) =
        *reinterpret_cast<const uint4*>(bPtr);

    __syncthreads();

    // ---- Compute: outer product per k, everything in registers.
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      // One 128-bit SMEM read each for the A strip and B strip.
      uint4 avv = *reinterpret_cast<const uint4*>(&As[k][tr * TM]);
      uint4 bvv = *reinterpret_cast<const uint4*>(&Bs[k][tc * TN]);
      const __half* ra_h = reinterpret_cast<const __half*>(&avv);
      const __half* rb_h = reinterpret_cast<const __half*>(&bvv);

      float ra[TM], rb[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) ra[i] = __half2float(ra_h[i]);
#pragma unroll
      for (int j = 0; j < TN; ++j) rb[j] = __half2float(rb_h[j]);

#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
    }

    __syncthreads();

    aPtr += BK;               // walk right along A's K dimension
    bPtr += (int64_t)BK * N;  // walk down B's K dimension
  }

  // ---- Epilogue: convert and write the TM x TN micro-tile.
  // Scalar stores; negligible vs. the K loop for large K. Vectorize later
  // if NCU ever shows it mattering.
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int64_t r = rowBase + tr * TM + i;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int64_t c = colBase + tc * TN + j;
      float out = alpha * acc[i][j];
      if (beta != 0.f) out += beta * __half2float(C[r * N + c]);
      C[r * N + c] = __float2half(out);
    }
  }
}

// Launcher — matches the harness's (M, N, K, alpha, A, B, beta, C, stream)
// shape; adapt the signature to the kernel-registry interface as needed.
void launch(const half* A, const half* B, half* C,
            int M, int N, int K, float alpha, float beta,
            cudaStream_t stream) {
  assert(M % BM == 0 && N % BN == 0 && K % BK == 0);
  assert(K % 8 == 0 && N % 8 == 0);
  assert((reinterpret_cast<uintptr_t>(A) & 0xF) == 0);
  assert((reinterpret_cast<uintptr_t>(B) & 0xF) == 0);
  assert((reinterpret_cast<uintptr_t>(C) & 0xF) == 0);

  dim3 grid(N / BN, M / BM);
  hgemm_smem_regtile<<<grid, THREADS, 0, stream>>>(M, N, K, alpha, A, B, beta,
                                                   C);
}

const bool _registered = register_kernel({"simt_tiled", launch});

}  // namespace m1
