// Single-token grouped-query decode over the valid prefix of a token-major KV cache.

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
constexpr int N_Q = 1;
constexpr int LONG_CONTEXT = 4096;

constexpr int WARP_SIZE = 32;
constexpr int warps_per_block = 1;
constexpr int threads_per_block = WARP_SIZE * warps_per_block;

template <int D>
__global__ void attention(const float* __restrict__ Q,
                          const float* __restrict__ K,
                          const float* __restrict__ V, float* __restrict__ O,
                          int kv_tokens) {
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
  for (int k = 0; k < kv_tokens; ++k) {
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

// Compute one score row per head for the single decode query.
std::vector<double> attention_reference(const std::vector<float>& Q,
                                        const std::vector<float>& K,
                                        const std::vector<float>& V,
                                        int kv_tokens) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  std::vector<double> output(D_Q, 0.0);
  std::vector<double> scores(kv_tokens);
  for (int head_q = 0; head_q < H_Q; ++head_q) {
    const int query_offset = head_q * D;
    const int kv_head_offset = (head_q / G) * D;
    for (int k = 0; k < kv_tokens; ++k) {
      const size_t key_offset = static_cast<size_t>(k) * D_KV + kv_head_offset;
      double dot = 0.0;
      for (int d = 0; d < D; ++d) {
        dot += static_cast<double>(Q[query_offset + d]) * K[key_offset + d];
      }
      scores[k] = dot * scale;
    }

    const double max_score = *std::max_element(scores.begin(), scores.end());
    double total = 0.0;
    for (double& score : scores) {
      score = std::exp(score - max_score);
      total += score;
    }
    for (int k = 0; k < kv_tokens; ++k) {
      const size_t value_offset = static_cast<size_t>(k) * D_KV + kv_head_offset;
      const double weight = scores[k] / total;
      for (int d = 0; d < D; ++d) {
        output[query_offset + d] += weight * V[value_offset + d];
      }
    }
  }
  return output;
}

std::vector<float> run_kernel(const std::vector<float>& Q,
                              const std::vector<float>& K,
                              const std::vector<float>& V, int kv_tokens) {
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
  const dim3 grid(H_Q, N_Q);

  attention<D><<<grid, block>>>(device_q, device_k, device_v, device_o, kv_tokens);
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
bool check_output(const char* name, int kv_tokens, const std::vector<T>& actual,
                  const std::vector<double>& expected, double atol,
                  double rtol) {
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "%s (KV tokens=%d): got %zu elements, expected %zu\n",
                 name, kv_tokens, actual.size(), expected.size());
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
            "%s (KV tokens=%d), head %zu, feature %zu: got %.9g, expected %.9g\n",
            name, kv_tokens, i / D, i % D, static_cast<double>(actual[i]),
            expected[i]);
      }
    }
  }
  std::printf("%s %s (KV tokens=%d, max absolute error %.3g, %zu mismatches)\n",
              failures == 0 ? "PASS" : "FAIL", name, kv_tokens, max_error,
              failures);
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
  for (const int kv_tokens : {1, 3, 17, 128, LONG_CONTEXT}) {
    const size_t kv_elements = static_cast<size_t>(kv_tokens) * D_KV;
    std::vector<float> Q(D_Q), K(kv_elements), V(kv_elements);
    for (float& q : Q) {
      q = uniform(rng);
    }
    for (size_t i = 0; i < kv_elements; ++i) {
      K[i] = uniform(rng);
      V[i] = uniform(rng);
    }

    const char* name = "random inputs";
    std::vector<double> expected_kv;
    if (kv_tokens == 1) {
      name = "single cached token";
      // Give each KV head a distinct first feature to check the grouping.
      for (int head = 0; head < H_KV; ++head) {
        V[head * D] = static_cast<float>(head);
      }
      expected_kv.assign(V.begin(), V.end());
    } else if (kv_tokens == 3 || kv_tokens == LONG_CONTEXT) {
      name = "uniform scores";
      std::fill(Q.begin(), Q.end(), 0.0f);
      expected_kv.resize(D_KV, 0.0);
      for (int k = 0; k < kv_tokens; ++k) {
        const size_t token_offset = static_cast<size_t>(k) * D_KV;
        for (int d = 0; d < D_KV; ++d) {
          expected_kv[d] += V[token_offset + d];
        }
      }
      for (double& value : expected_kv) {
        value /= kv_tokens;
      }
    } else if (kv_tokens == 17) {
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
    const auto reference = attention_reference(Q, K, V, kv_tokens);
    if (!expected_kv.empty()) {
      // Each KV result appears in four consecutive query heads.
      std::vector<double> expected;
      expected.reserve(D_Q);
      for (int head = 0; head < H_KV; ++head) {
        const auto values = expected_kv.begin() + head * D;
        for (int group_index = 0; group_index < G; ++group_index) {
          expected.insert(expected.end(), values, values + D);
        }
      }
      std::printf("CPU reference: ");
      passed &= check_output(name, kv_tokens, reference, expected, 1e-12, 0.0);
    }
    if (!cpu_only) {
      const auto output = run_kernel(Q, K, V, kv_tokens);
      std::printf("CUDA comparison: ");
      passed &= check_output(name, kv_tokens, output, reference, 1e-5, 1e-4);
    }
  }
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
