// Unmasked grouped-query attention with token-major float inputs.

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

constexpr int D = 128;
constexpr int H_Q = 32;
constexpr int H_KV = 8;
constexpr int D_Q = D * H_Q;
constexpr int D_KV = D * H_KV;
constexpr int G = H_Q / H_KV;

constexpr int WARP_SIZE = 32;
constexpr int warps_per_block = 1;
constexpr int threads_per_block = WARP_SIZE * warps_per_block;

template <int D>
__global__ void attention(const float* __restrict__ Q,
                          const float* __restrict__ K,
                          const float* __restrict__ V, float* __restrict__ O,
                          size_t N) {
  const int warp = blockIdx.y;
  const int lane = threadIdx.x;
  const int head_q = blockIdx.x;
  const int head_kv = head_q / G;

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
      s += Q[warp * D_Q + head_q * D + lane + q] *
           K[k * D * H_KV + head_kv * D + lane + q];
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
      a[d] = alpha * a[d] + p * V[k * D * H_KV + head_kv * D + lane + q];
    }
  }

  for (int q = 0; q < D; q += threads_per_block) {
    int d = lane + q;
    O[warp * D_Q + head_q * D + d] = a[d] / l;
  }
}

// Compute one score row per query token and head using a max-subtracted softmax.
std::vector<double> attention_reference(const std::vector<float>& Q,
                                        const std::vector<float>& K,
                                        const std::vector<float>& V, int N) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  std::vector<double> output(static_cast<size_t>(N) * D_Q, 0.0);
  std::vector<double> scores(N);
  for (int i = 0; i < N; ++i) {
    for (int head_q = 0; head_q < H_Q; ++head_q) {
      const int head_kv = head_q / G;
      const size_t query_offset = static_cast<size_t>(i) * D_Q + head_q * D;
      for (int j = 0; j < N; ++j) {
        const size_t key_offset = static_cast<size_t>(j) * D_KV + head_kv * D;
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
          dot += static_cast<double>(Q[query_offset + d]) * K[key_offset + d];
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
        const size_t value_offset = static_cast<size_t>(j) * D_KV + head_kv * D;
        const double weight = scores[j] / total;
        for (int d = 0; d < D; ++d) {
          output[query_offset + d] += weight * V[value_offset + d];
        }
      }
    }
  }
  return output;
}

std::vector<float> run_kernel(const std::vector<float>& Q,
                              const std::vector<float>& K,
                              const std::vector<float>& V, int N) {
  const size_t q_bytes = Q.size() * sizeof(float);
  const size_t kv_bytes = K.size() * sizeof(float);
  float *device_q, *device_k, *device_v, *device_o;
  CUDA_CHECK(cudaMalloc(&device_q, q_bytes));
  CUDA_CHECK(cudaMalloc(&device_k, kv_bytes));
  CUDA_CHECK(cudaMalloc(&device_v, kv_bytes));
  CUDA_CHECK(cudaMalloc(&device_o, q_bytes));
  CUDA_CHECK(cudaMemcpy(device_q, Q.data(), q_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_k, K.data(), kv_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_v, V.data(), kv_bytes, cudaMemcpyHostToDevice));
  // Initialize output to NaNs so missing writes fail the comparison.
  CUDA_CHECK(cudaMemset(device_o, 0xff, q_bytes));

  const dim3 block(threads_per_block);
  const dim3 grid(H_Q, static_cast<unsigned int>(N));

  attention<D><<<grid, block>>>(device_q, device_k, device_v, device_o, N);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> output(Q.size());
  CUDA_CHECK(
      cudaMemcpy(output.data(), device_o, q_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(device_o));
  CUDA_CHECK(cudaFree(device_v));
  CUDA_CHECK(cudaFree(device_k));
  CUDA_CHECK(cudaFree(device_q));
  return output;
}

template <typename T>
bool check_output(const char* name, int N, const std::vector<T>& actual,
                  const std::vector<double>& expected, double atol,
                  double rtol) {
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "%s (N=%d): got %zu elements, expected %zu\n", name, N,
                 actual.size(), expected.size());
    return false;
  }

  double max_error = 0.0;
  size_t failures = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double error = std::isfinite(actual[i]) && std::isfinite(expected[i])
                             ? std::abs(actual[i] - expected[i])
                             : std::numeric_limits<double>::infinity();
    max_error = std::max(max_error, error);
    if (!std::isfinite(error) || error > atol + rtol * std::abs(expected[i])) {
      if (failures++ == 0) {
        std::fprintf(
            stderr,
            "%s (N=%d), token %zu, head %zu, feature %zu: got %.9g, expected %.9g\n",
            name, N, i / D_Q, (i % D_Q) / D, i % D,
            static_cast<double>(actual[i]), expected[i]);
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
    const size_t q_elements = static_cast<size_t>(N) * D_Q;
    const size_t kv_elements = static_cast<size_t>(N) * D_KV;
    std::vector<float> Q(q_elements), K(kv_elements), V(kv_elements);
    for (float& q : Q) {
      q = uniform(rng);
    }
    for (size_t i = 0; i < kv_elements; ++i) {
      K[i] = uniform(rng);
      V[i] = uniform(rng);
    }

    const char* name = "random inputs";
    std::vector<double> expected_kv;
    if (N == 1) {
      name = "single token";
      // Give each KV head a distinct first feature to check the grouping.
      for (int head = 0; head < H_KV; ++head) {
        V[head * D] = static_cast<float>(head);
      }
      expected_kv.assign(V.begin(), V.end());
    } else if (N == 3) {
      name = "uniform scores";
      std::fill(Q.begin(), Q.end(), 0.0f);
      expected_kv.resize(D_KV);
      for (int d = 0; d < D_KV; ++d) {
        expected_kv[d] =
            (static_cast<double>(V[d]) + V[D_KV + d] + V[2 * D_KV + d]) / 3.0;
      }
    } else if (N == 17) {
      name = "large scores";
      std::fill(Q.begin(), Q.end(), 16.0f);
      const auto last_key = K.end() - D_KV;
      std::fill(K.begin(), last_key, -16.0f);
      std::fill(last_key, K.end(), 16.0f);
      // The last token's score dominates the softmax for every head.
      expected_kv.assign(V.end() - D_KV, V.end());
    }

    if (cpu_only && expected_kv.empty()) {
      continue;
    }
    const auto reference = attention_reference(Q, K, V, N);
    if (!expected_kv.empty()) {
      // Each KV result appears in four consecutive query heads of every token.
      std::vector<double> expected;
      expected.reserve(q_elements);
      for (int token = 0; token < N; ++token) {
        for (int head = 0; head < H_KV; ++head) {
          const auto values = expected_kv.begin() + head * D;
          for (int group_index = 0; group_index < G; ++group_index) {
            expected.insert(expected.end(), values, values + D);
          }
        }
      }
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
