#include <cuda.h>

constexpr int BLOCK_SIZE = 32;
constexpr int Q_BLOCK_SIZE = 16;
constexpr int threads_per_cuda_block = 32;

struct BlockQ4 {
  float scale;
  uint8_t qs[Q_BLOCK_SIZE];
};

__global__ void gemv_q4(const BlockQ4* __restrict__ W,
                        const float* __restrict__ x, float* __restrict__ y,
                        int M, int K) {
  // y = Wx
  // W: M * K
  // x: K * 1
  // y: M * 1

  // one warp per CUDA block
  // one warp per output row

  // So we implement for one warp

  const int warp = threadIdx.y;
  const int lane = threadIdx.x;
  const int block = blockIdx.y;
  const int q_blocks_per_row = K / BLOCK_SIZE; // or (K / 2) / Q_BLOCK_SIZE;

  // * 2 in this loop is because each warp processes 64 elements
  for (int k = 0; k < K; k += threads_per_cuda_block) {
    // Each warp at each iteration reads two quantization blocks since each is
    // 16 elements which means each lane can unpack two floats. In other words,
    // each warp can process 64 unpacked floats
    //
    // One warp per row
    const auto q_block =
        W[block * q_blocks_per_row + (k + lane) / Q_BLOCK_SIZE];
    const float scale = q_block.scale;
    const float float0 = ((q_block.qs[lane % Q_BLOCK_SIZE] >> 4) - 8) * scale;
    const float float1 = ((q_block.qs[lane % Q_BLOCK_SIZE] & 0x0F) - 8) * scale;

    y[block]      = float0 * x[k];
    y[block + 1]  = float1 * x[k];
  }
}