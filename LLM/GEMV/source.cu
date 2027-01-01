// FP32 GEMV: y = A * x
//   A: M x K, row-major
//   x: K
//   y: M
//
// Kernel strategy: one warp per output row.
//   - Each lane strides across the row, accumulating a partial dot product
//     (float4 loads when K % 4 == 0, scalar otherwise).
//   - Partials are combined with a warp shuffle reduction; lane 0 writes y.
//   - Warps grid-stride over rows, so ANY grid size is correct. The only
//     requirement on the block is that its thread count is a multiple of 32
//     (any 1D/2D/3D shape is fine; threads are linearised).
//
// Usage: ./gemv [M] [K] [iters]

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                    \
  do {                                                                      \
    cudaError_t err_ = (call);                                              \
    if (err_ != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, \
                   __LINE__, cudaGetErrorString(err_));                     \
      std::exit(EXIT_FAILURE);                                              \
    }                                                                       \
  } while (0)

constexpr int WARP_SIZE = 32;
constexpr int threads_per_warp = 32;
constexpr int M = 4096;
constexpr int K = 4096;

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

__global__ void gemv_naive(const float* __restrict__ A,
                           const float* __restrict__ x, float* __restrict__ y,
                           int M, int K) {
  // A: M x K
  // x: K x 1
  // y: M x 1
  const int row = blockDim.y * blockIdx.y + threadIdx.y;

  if (row >= M) return;

  //  Each thread calculates one output
  float sum = 0.0f;
  for (int k = 0; k < K; ++k) {
    sum += A[row * K + k] * x[k];
  }

  y[row] = sum;
}

__global__ void gemv_warps_0(const float* __restrict__ A,
                             const float* __restrict__ x, float* __restrict__ y,
                             int M, int K) {
  // A: M x K
  // x: K x 1
  // y: M x 1
  const int row = blockIdx.y;
  const int lane = threadIdx.x;
  const int base_row = row * K;

  if (row >= M) return;

  float acc = 0.0f;
  float warp_sum = 0.0f;
  for (int k = 0; k < K; k += threads_per_warp) {
    if (k + lane < K) {
      acc += A[base_row + k + lane] * x[k + lane];
    }

    acc = warp_reduce_sum(acc);

    if (lane == 0) {
      warp_sum += acc;
    }

    acc = 0.0f;
  }

  if (lane == 0) {
    y[row] = warp_sum;
  }
}

__global__ void gemv_warps(const float* __restrict__ A,
                           const float* __restrict__ x, float* __restrict__ y,
                           int M, int K) {
  // A: M x K
  // x: K x 1
  // y: M x 1
  const int row = blockIdx.x;  // Choosing x over y because CUDA limits the
                               // grid's Y dimension to 65,535, whereas the X
                               // dimension supports up to 2^31 - 1 blocks.
  const int lane = threadIdx.x;
  const int base_row = row * K;

  if (row >= M) return;

  float acc = 0.0f;
  for (int k = 0; k < K; k += threads_per_warp) {
    if (k + lane < K) {
      acc += A[base_row + k + lane] * x[k + lane];
    }
  }

  acc = warp_reduce_sum(acc);

  if (lane == 0) {
    y[row] = acc;
  }
}

__global__ void gemv_warps_per_block_per_row(const float* __restrict__ A,
                                             const float* __restrict__ x,
                                             float* __restrict__ y, int M,
                                             int K) {
  // A: M x K
  // x: K x 1
  // y: M x 1
  const int row = blockIdx.y;
  const int lane = threadIdx.x % 32;
  const int base_row = row * K;
  const int base_col = (threadIdx.x / 32) * 32;
  const int warps_per_block =
      1;  // blockDim.x / threads_per_warp;  // 128 / 32 = 4
  const int warp = threadIdx.x / 32;

  if (row >= M) return;

  // As big as warps_per_block
  __shared__ float shmem[4];

  float acc = 0.0f;
  for (int k = base_col; k < K; k += warps_per_block * threads_per_warp) {
    if (lane + k < K) {
      acc += A[base_row + lane + k] * x[lane + k];
    }
  }

  acc = warp_reduce_sum(acc);

  if (lane == 0) {
    shmem[warp] = acc;
  }
  __syncthreads();

  if (warp == 0 && lane == 0) {
    float sum = 0.0f;
    for (int i = 0; i < warps_per_block; ++i) {
      sum += shmem[i];
    }
    y[row] = sum;
  }
}

static void get_launch_config_naive(int M, int K, dim3& grid, dim3& block) {
  (void)M;
  (void)K;
  block = dim3(1, 32);
  grid = dim3(1, (M + block.y - 1) / block.y);
}

static void get_launch_config_warps(int M, int K, dim3& grid, dim3& block) {
  (void)M;
  (void)K;
  block = dim3(threads_per_warp);
  grid = dim3(M);  // Going x major over y because CUDA limits the
                   // grid's Y dimension to 65,535, whereas the X
                   // dimension supports up to 2^31 - 1 blocks.
}

static void get_launch_config_warps_per_block_per_row(int M, int K, dim3& grid,
                                                      dim3& block) {
  (void)M;
  (void)K;
  block = dim3(4 * threads_per_warp);
  grid = dim3(1, M);
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

static void gemv_cpu(const std::vector<float>& A, const std::vector<float>& x,
                     std::vector<double>& y, int M, int K) {
  for (int i = 0; i < M; ++i) {
    double acc = 0.0;
    const float* a = &A[static_cast<size_t>(i) * K];
    for (int k = 0; k < K; ++k) acc += static_cast<double>(a[k]) * x[k];
    y[i] = acc;
  }
}

// ---------------------------------------------------------------------------
// Benchmark driver: each kernel is paired with its own launch-config function.
// ---------------------------------------------------------------------------

using GemvKernel = void (*)(const float* __restrict__,
                            const float* __restrict__, float* __restrict__, int,
                            int);
using LaunchConfigFn = void (*)(int, int, dim3&, dim3&);

struct KernelEntry {
  const char* name;
  GemvKernel kernel;
  LaunchConfigFn config;
};

static const KernelEntry kKernels[] = {
    {"gemv_naive", gemv_naive, get_launch_config_naive},
    {"gemv_warps", gemv_warps, get_launch_config_warps},
    {"gemv_warps_per_block_per_row", gemv_warps_per_block_per_row,
     get_launch_config_warps_per_block_per_row},
};

struct DeviceBuffers {
  const float* A;
  const float* x;
  float* y;
};

// Runs one kernel: correctness check against `ref`, then timing.
// Returns true on PASS.
static bool run_kernel(const KernelEntry& e, const DeviceBuffers& d,
                       const std::vector<double>& ref, int M, int K, int iters,
                       cudaEvent_t start, cudaEvent_t stop) {
  dim3 grid, block;
  e.config(M, K, grid, block);
  std::printf("\n[%s] grid=(%u,%u,%u) block=(%u,%u,%u)\n", e.name, grid.x,
              grid.y, grid.z, block.x, block.y, block.z);

  const unsigned threads = block.x * block.y * block.z;
  if (threads == 0 || grid.x * grid.y * grid.z == 0) {
    std::printf("SKIP: empty launch config\n");
    return false;
  }

  // Correctness (y poisoned with NaN so unwritten rows are caught).
  CUDA_CHECK(cudaMemset(d.y, 0xFF, M * sizeof(float)));
  e.kernel<<<grid, block>>>(d.A, d.x, d.y, M, K);
  cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::printf("LAUNCH FAILED: %s\n", cudaGetErrorString(err));
    // Sticky errors (e.g. illegal address) poison the context; bail out.
    if (cudaGetLastError() != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
      std::exit(EXIT_FAILURE);
    return false;
  }

  std::vector<float> hy(M);
  CUDA_CHECK(
      cudaMemcpy(hy.data(), d.y, M * sizeof(float), cudaMemcpyDeviceToHost));

  // Tolerance scales with sqrt(K): fp32 accumulation of K terms in [-1,1].
  const double tol = 1e-5 * std::sqrt(static_cast<double>(K)) * 4.0 + 1e-5;
  double max_err = 0.0;
  int bad = 0, first_bad = -1;
  for (int i = 0; i < M; ++i) {
    const double e_abs = std::fabs(static_cast<double>(hy[i]) - ref[i]);
    if (!(e_abs <= tol)) {  // also catches NaN
      if (first_bad < 0) first_bad = i;
      ++bad;
    }
    if (e_abs > max_err || std::isnan(e_abs)) max_err = e_abs;
  }
  if (bad) {
    std::printf(
        "FAIL: %d/%d rows wrong (first row %d: gpu=%f ref=%f), max_err=%g "
        "tol=%g\n",
        bad, M, first_bad, hy[first_bad], ref[first_bad], max_err, tol);
  } else {
    std::printf("PASS: max_abs_err=%g (tol=%g)\n", max_err, tol);
  }

  // Timing (reported even on FAIL, so you can watch perf while iterating).
  for (int i = 0; i < 10; ++i)  // warmup
    e.kernel<<<grid, block>>>(d.A, d.x, d.y, M, K);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i)
    e.kernel<<<grid, block>>>(d.A, d.x, d.y, M, K);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());
  float ms_total = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
  const double ms = ms_total / iters;

  // GEMV is memory bound: bytes = A + x + y.
  const double bytes = (static_cast<double>(M) * K + K + M) * sizeof(float);
  const double flops = 2.0 * static_cast<double>(M) * K;
  std::printf("time: %.4f ms   bandwidth: %.2f GB/s   %.2f GFLOP/s\n", ms,
              bytes / (ms * 1e6), flops / (ms * 1e6));
  return bad == 0;
}

// Usage: ./gemv [M] [K] [iters] [kernel_name]   (kernel_name optional filter)
int main(int argc, char** argv) {
  // const int M = argc > 1 ? std::atoi(argv[1]) : 4096;
  // const int K = argc > 2 ? std::atoi(argv[2]) : 4096;
  const int iters = argc > 3 ? std::atoi(argv[3]) : 100;
  const char* only = argc > 4 ? argv[4] : nullptr;
  if (M <= 0 || K <= 0 || iters <= 0) {
    std::fprintf(stderr, "usage: %s [M>0] [K>0] [iters>0] [kernel_name]\n",
                 argv[0]);
    return EXIT_FAILURE;
  }

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
  std::printf("M=%d K=%d iters=%d\n", M, K, iters);

  // Host data
  const size_t a_elems = static_cast<size_t>(M) * K;
  std::vector<float> hA(a_elems), hx(K);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto& v : hA) v = dist(rng);
  for (auto& v : hx) v = dist(rng);

  std::vector<double> ref(M);
  gemv_cpu(hA, hx, ref, M, K);

  // Device data
  float *dA, *dx, *dy;
  CUDA_CHECK(cudaMalloc(&dA, a_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dx, K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dy, M * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), a_elems * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  const DeviceBuffers d{dA, dx, dy};
  int failures = 0, ran = 0;
  for (const auto& e : kKernels) {
    if (only && std::strcmp(only, e.name) != 0) continue;
    ++ran;
    if (!run_kernel(e, d, ref, M, K, iters, start, stop)) ++failures;
  }
  if (ran == 0) std::fprintf(stderr, "No kernel named '%s'\n", only);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(dA));
  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dy));
  return (failures || ran == 0) ? EXIT_FAILURE : EXIT_SUCCESS;
}
