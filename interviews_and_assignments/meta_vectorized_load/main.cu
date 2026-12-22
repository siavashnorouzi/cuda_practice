#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                          \
  do {                                                            \
    cudaError_t err_ = (call);                                    \
    if (err_ != cudaSuccess) {                                    \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n",            \
                   cudaGetErrorString(err_), __FILE__, __LINE__); \
      std::exit(EXIT_FAILURE);                                    \
    }                                                             \
  } while (0)

__global__ void vector_add(const float* __restrict__ a,
                           const float* __restrict__ b, float* __restrict__ c,
                           int n) {
  // Grid-stride loop
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += blockDim.x * gridDim.x) {
    c[i] = a[i] + b[i];
  }
}

__global__ void vector_add_float2(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C, int n) {
  const size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n / 2) return;

  const float2* A_2 = reinterpret_cast<const float2*>(A);
  const float2* B_2 = reinterpret_cast<const float2*>(B);
  float2* C_2 = reinterpret_cast<float2*>(C);

  C_2[i].x = A_2[i].x + B_2[i].x;
  C_2[i].y = A_2[i].y + B_2[i].y;
}

__global__ void vector_add_float3(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C, int n) {
  const size_t i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i >= n / 3) return;

  const float3* A2 = reinterpret_cast<const float3*>(A);
  const float3* B2 = reinterpret_cast<const float3*>(B);
  float3* C2 = reinterpret_cast<float3*>(C);

  C2[i].x = A2[i].x + B2[i].x;
  C2[i].y = A2[i].y + B2[i].y;
  C2[i].z = A2[i].z + B2[i].z;
}

__global__ void vector_add_float4(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C, int n) {
  const size_t i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i >= n / 4) return;

  const float4* A2 = reinterpret_cast<const float4*>(A);
  const float4* B2 = reinterpret_cast<const float4*>(B);
  float4* C2 = reinterpret_cast<float4*>(C);

  C2[i].x = A2[i].x + B2[i].x;
  C2[i].y = A2[i].y + B2[i].y;
  C2[i].z = A2[i].z + B2[i].z;
  C2[i].w = A2[i].w + B2[i].w;
}

struct KernelSpec {
  const char* name;
  void (*fn)(const float*, const float*, float*, int);
  int elems_per_thread;  // how many floats each thread handles
};

int main(int argc, char** argv) {
  const int n = (argc > 1) ? std::atoi(argv[1]) : (1 << 24);
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);

  // Host data
  std::vector<float> h_a(n), h_b(n), h_c(n);
  for (int i = 0; i < n; ++i) {
    h_a[i] = static_cast<float>(i);
    h_b[i] = 2.0f * static_cast<float>(i);
  }

  // Device data
  float *d_a, *d_b, *d_c;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));
  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

  const KernelSpec kernels[] = {
      {"scalar", vector_add, 1},
      {"float2", vector_add_float2, 2},
      {"float3", vector_add_float3, 3},
      {"float4", vector_add_float4, 4},
  };

  const int block = 256;
  const int iters = 20;

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  std::printf("n = %d floats (%.1f MB per array), block = %d, iters = %d\n\n",
              n, bytes / 1e6, block, iters);
  std::printf("%-8s %10s %12s %10s %8s  %s\n", "kernel", "grid", "time (ms)",
              "GB/s", "speedup", "check");

  int total_errors = 0;
  float baseline_ms = 0.0f;

  for (const KernelSpec& k : kernels) {
    const int work_items = n / k.elems_per_thread;
    const int covered = work_items * k.elems_per_thread;  // floats written
    const int grid = (work_items + block - 1) / block;

    // Clear output so a kernel can't pass on a previous kernel's results.
    CUDA_CHECK(cudaMemset(d_c, 0, bytes));

    // Warm-up
    k.fn<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed runs
    CUDA_CHECK(cudaEventRecord(start));
    for (int it = 0; it < iters; ++it) {
      k.fn<<<grid, block>>>(d_a, d_b, d_c, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= iters;
    if (baseline_ms == 0.0f) baseline_ms = ms;

    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // Verify the elements this kernel is responsible for.
    int errors = 0;
    for (int i = 0; i < covered; ++i) {
      const float expected = h_a[i] + h_b[i];
      if (std::fabs(h_c[i] - expected) > 1e-5f * std::fabs(expected)) {
        if (errors < 5) {
          std::fprintf(stderr, "[%s] mismatch at %d: got %f, expected %f\n",
                       k.name, i, h_c[i], expected);
        }
        ++errors;
      }
    }
    total_errors += errors;

    // Bandwidth based on bytes the kernel actually moves (2 reads + 1 write).
    const double moved = 3.0 * covered * sizeof(float);
    const double gbps = moved / (ms * 1e-3) / 1e9;

    char check[64];
    if (errors) {
      std::snprintf(check, sizeof(check), "FAILED (%d errors)", errors);
    } else if (covered < n) {
      std::snprintf(check, sizeof(check), "ok, %d tail elem(s) not computed",
                    n - covered);
    } else {
      std::snprintf(check, sizeof(check), "ok");
    }

    std::printf("%-8s %10d %12.3f %10.2f %7.2fx  %s\n", k.name, grid, ms, gbps,
                baseline_ms / ms, check);
  }

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  return total_errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
