#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>

constexpr int BLOCK_SIZE = 32;

struct BlockQ4 {
  float scale;
  uint8_t qs[BLOCK_SIZE / 2];
};

// Fill an fp32 array with random values from N(mean, stddev).
// Pass a fixed seed so you get the same data on every run.
void fill_random(float* out, int n, float mean = 0.0f, float stddev = 1.0f,
                 uint32_t seed = 42) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(mean, stddev);
  for (int i = 0; i < n; ++i) out[i] = dist(rng);
}

void quantize_to_blocks(const float* fp32, BlockQ4* out, const int N,
                        const int Q) {
  if (N == 0 || Q == 0) return;
  int q_idx = 0;
  for (int n = 0; n < N; n += BLOCK_SIZE) {
    float max = 0.0f;
    for (int e = n; e < n + BLOCK_SIZE; ++e) {
      max = std::fmaxf(std::fabs(fp32[e]), max);
    }

    const float scale = max / 7.0f;
    out[q_idx].scale = scale;
    if (scale == 0.0f) {
      memset(out[q_idx].qs, 0x88, BLOCK_SIZE / 2);
    } else {
      for (int e = n; e < n + BLOCK_SIZE; e += 2) {
        uint8_t u0 = static_cast<uint8_t>(
            std::clamp<long>(std::lround(fp32[e] / scale), -7, 7) + 8);
        uint8_t u1 = static_cast<uint8_t>(
            std::clamp<long>(std::lround(fp32[e + 1] / scale), -7, 7) + 8);

        out[q_idx].qs[(e - n) / 2] = (u0 << 4) | u1;
      }
    }

    q_idx++;
  }
}

void dequantize(const BlockQ4* in, float* out, const int N_Q, const int N_F)
{
  int f_idx = 0;
  for (int nq = 0; nq < N_Q; ++nq)
  {
    const auto q_array = in[nq].qs;
    const float scale = in[nq].scale;
    for (int i = 0; i < BLOCK_SIZE / 2; ++i)
    {
      const uint8_t q = q_array[i];
      const float f1 = ((q & 0x0F) - 8) * scale;
      const float f0 = ((q >> 4) - 8) * scale;

      out[f_idx] = f0;
      out[f_idx + 1] = f1;
      f_idx += 2;
    }
  }
}

int main() {
  constexpr int N_F = 128;
  constexpr int N_Q = 4;
  float fp32[N_F];
  float dequantized_fp32[N_F];
  fill_random(fp32, N_F);
  std::memset(dequantized_fp32, 0.0f, N_F);

  BlockQ4 int4[N_Q];
  devide_to_blocks(fp32, int4, N_F, N_Q);

  return 0;
}