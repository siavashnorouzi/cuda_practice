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

// =========================
// Assuming:
// N = 128 tokens
// D = 64 features per token
// A single attention head for now
// Q, K (non-transposed), V already computed --> each is 128 x 64

constexpr int WARP_SIZE = 32;
constexpr int warps_per_block = 1;
constexpr int threads_per_block = WARP_SIZE * warps_per_block;
constexpr int D = 64;

template <int D>
__global__ void attention(const float* __restrict__ Q,
                          const float* __restrict__ K,
                          const float* __restrict__ V, float* __restrict__ O,
                          size_t N) {
  const int warp = blockIdx.y;
  const int lane = threadIdx.x;

  // Each warp calculates one output row
  // online attention requirements:
  float m = -1.0f * INFINITY;  // maximum score seen so far
  float l = 0.0f;              // running sum of normalized exponentials
  float a[D] = {0.0f};         // running weighted-value accumulator

  float s = 0.0f;

  // Each warp calculates one row of Q . K ^ T
  // which means one thread processes two elements

  // This is for one row per warp
  for (int k = 0; k < N; ++k) {
    s = 0.0f;
    for (int q = 0; q < D; q += threads_per_block) {
      s += Q[warp * D + q + lane] * K[k * D + q + lane];
    }

    // reduce accross all 32 lanes
    for (int offset = 16; offset > 0; offset /= 2) {
      s += __shfl_down_sync(0xffffffff, s, offset);
    }

    // we can proceed with lane 0 only too, but
    // we can also broadcast the result to other threads
    // so each thread can eventually populate two elements of a

    s = __shfl_sync(0xffffffff, s, 0);

    s *= rsqrt(float(D));

    float m_new = fmaxf(m, s);
    float alpha = exp(m - m_new);
    float p = exp(s - m_new);
    float l_new = alpha * l + p;
    m = m_new;
    l = l_new;

    for (int q = 0; q < D; q += threads_per_block) {
      int d = lane + q;
      a[d] = alpha * a[d] + p * V[k * D + d];
    }
  }

  for (int q = 0; q < D; q += threads_per_block) {
    int d = lane + q;
    O[warp * D + d] = a[d] / l;
  }
}

// Compute one full score row at a time, using a max-subtracted softmax.
std::vector<double> attention_reference(const std::vector<float>& Q,
                                        const std::vector<float>& K,
                                        const std::vector<float>& V, int N) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  std::vector<double> output(N * D, 0.0);
  std::vector<double> scores(N);
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      double dot = 0.0;
      for (int d = 0; d < D; ++d) {
        dot += static_cast<double>(Q[i * D + d]) * K[j * D + d];
      }
      scores[j] = dot * scale;
    }

    const double max_score = *std::max_element(scores.begin(), scores.end());
    double total = 0.0;
    for (double& score : scores) {
      score = std::exp(score - max_score);
      total += score;
    }
    for (int j = 0; j < N; ++j) {
      const double weight = scores[j] / total;
      for (int d = 0; d < D; ++d) {
        output[i * D + d] += weight * V[j * D + d];
      }
    }
  }
  return output;
}

std::vector<float> run_kernel(const std::vector<float>& Q,
                              const std::vector<float>& K,
                              const std::vector<float>& V, int N) {
  const size_t bytes = Q.size() * sizeof(float);
  float *device_q, *device_k, *device_v, *device_o;
  CUDA_CHECK(cudaMalloc(&device_q, bytes));
  CUDA_CHECK(cudaMalloc(&device_k, bytes));
  CUDA_CHECK(cudaMalloc(&device_v, bytes));
  CUDA_CHECK(cudaMalloc(&device_o, bytes));
  CUDA_CHECK(cudaMemcpy(device_q, Q.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_k, K.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_v, V.data(), bytes, cudaMemcpyHostToDevice));
  // Initialize output to NaNs so missing writes fail the comparison.
  CUDA_CHECK(cudaMemset(device_o, 0xff, bytes));

  attention<D><<<dim3(1, N), threads_per_block>>>(device_q, device_k, device_v,
                                                 device_o, N);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> output(Q.size());
  CUDA_CHECK(cudaMemcpy(output.data(), device_o, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(device_o));
  CUDA_CHECK(cudaFree(device_v));
  CUDA_CHECK(cudaFree(device_k));
  CUDA_CHECK(cudaFree(device_q));
  return output;
}

template <typename T>
bool check_output(const char* name, int N, const std::vector<T>& actual,
                  const std::vector<double>& expected, double atol, double rtol) {
  double max_error = 0.0;
  size_t failures = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double error = std::isfinite(actual[i]) && std::isfinite(expected[i])
                             ? std::abs(actual[i] - expected[i])
                             : std::numeric_limits<double>::infinity();
    max_error = std::max(max_error, error);
    if (!std::isfinite(error) || error > atol + rtol * std::abs(expected[i])) {
      if (failures++ == 0) {
        std::fprintf(stderr,
                     "%s (N=%d), row %zu, feature %zu: got %.9g, expected %.9g\n",
                     name, N, i / D, i % D, static_cast<double>(actual[i]),
                     expected[i]);
      }
    }
  }
  std::printf("%s %s (N=%d, max absolute error %.3g, %zu mismatches)\n",
              failures == 0 ? "PASS" : "FAIL", name, N, max_error, failures);
  return failures == 0;
}

int main(int argc, char** argv) {
  const bool cpu_only = argc == 2 && std::strcmp(argv[1], "--cpu-only") == 0;
  if (argc != 1 && !cpu_only) {
    std::fprintf(stderr, "Usage: %s [--cpu-only]\n", argv[0]);
    return EXIT_FAILURE;
  }

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  bool passed = true;
  for (const int N : {1, 3, 17, 128}) {
    std::vector<float> Q(N * D), K(N * D), V(N * D);
    for (int i = 0; i < N * D; ++i) {
      Q[i] = uniform(rng);
      K[i] = uniform(rng);
      V[i] = uniform(rng);
    }

    const char* name = "random inputs";
    std::vector<double> expected;
    if (N == 1) {
      name = "single token";
      expected.assign(V.begin(), V.end());
    } else if (N == 3) {
      name = "uniform scores";
      std::fill(Q.begin(), Q.end(), 0.0f);
      expected.resize(N * D);
      for (int d = 0; d < D; ++d) {
        const double mean = (static_cast<double>(V[d]) + V[D + d] +
                             V[2 * D + d]) / 3.0;
        for (int i = 0; i < N; ++i) {
          expected[i * D + d] = mean;
        }
      }
    } else if (N == 17) {
      name = "large scores";
      std::fill(Q.begin(), Q.end(), 16.0f);
      std::fill(K.begin(), K.end() - D, -16.0f);
      std::fill(K.end() - D, K.end(), 16.0f);
      // The score gap is 4096, so the last value dominates every row.
      for (int i = 0; i < N; ++i) {
        expected.insert(expected.end(), V.end() - D, V.end());
      }
    }

    if (cpu_only && expected.empty()) {
      continue;
    }
    const auto reference = attention_reference(Q, K, V, N);
    if (!expected.empty()) {
      std::printf("CPU reference: ");
      passed &= check_output(name, N, reference, expected, 1e-12, 0.0);
    }
    if (!cpu_only) {
      const auto output = run_kernel(Q, K, V, N);
      std::printf("CUDA comparison: ");
      passed &= check_output(name, N, output, reference, 1e-5, 1e-4);
    }
  }
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
