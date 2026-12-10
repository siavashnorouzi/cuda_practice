#include <algorithm>
#include <iostream>
#include <cmath>

float fp32_to_int8(const float* in, int8_t* out, const size_t N) {
  float max = 0.0f;
  for (size_t i = 0; i < N; ++i) {
    max = std::fmax(std::fabs(in[i]), max);
  }

  const float scale = (max == 0.0) ? 1.0 : (max) / static_cast<float>(127);

  for (size_t i = 0; i < N; ++i) {
    out[i] = static_cast<int8_t>(std::clamp<long>(std::lround(in[i] / scale), -127, 127));
  }

  return scale;
}

void int8_to_fp32(const int8_t* in, float* out, float scale, size_t N)
{
    for (size_t i = 0; i < N; ++i)
    {
        out[i] = in[i] * scale;
    }
}

void print_out_int8(const int8_t* in, size_t N) {
  for (size_t i = 0; i < N; ++i) {
    std::cout << static_cast<int>(in[i]) << " ";
  }
  std::cout << "\n";
}

void print_out_fp32(const float* in, size_t N)
{
    for (size_t i = 0; i < N; ++i) {
    std::cout << in[i] << " ";
  }
  std::cout << "\n";
}

int main() {
  const size_t N = 6;
  const float in[] = {-2.4, -1.2, 0, 0.6, 1.8, 2.4};
  float scale = 0.0f;
  int8_t quantized[N] = {0};
  float dequantized[N] = {0.0f};

  print_out_fp32(in, N);

  scale = fp32_to_int8(in, quantized, N);
  print_out_int8(quantized, N);

  int8_to_fp32(quantized, dequantized, scale, N);
  print_out_fp32(dequantized, N);

  return 0;
}