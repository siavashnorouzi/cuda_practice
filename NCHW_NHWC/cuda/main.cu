// NCHW <-> NHWC layout conversion (CUDA).
//
// Usage: ./nchw_nhwc [N C H W]   (default: 8 64 56 56)
//
// NCHW: element (n, c, h, w) lives at ((n*C + c)*H + h)*W + w
// NHWC: element (n, c, h, w) lives at ((n*H + h)*W + w)*C + c

#include <cuda_runtime.h>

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
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

struct Shape {
  int N, C, H, W;
  size_t size() const { return size_t(N) * C * H * W; }
};

constexpr size_t TILE_SIZE = 32;

// ---------------------------------------------------------------------------
// TODO: implement these kernels.
// ---------------------------------------------------------------------------
__global__ void nchw_to_nhwc_kernel_1(const float* __restrict__ src,
                                      float* __restrict__ dst, Shape s) {
  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;
  int n = blockDim.z * blockIdx.z + threadIdx.z;

  // src is NCHW
  // dst is NHWC

  int N = s.N;
  int C = s.C;
  int H = s.H;
  int W = s.W;

  if (row >= H || col >= W || n >= N) return;

  for (int c = 0; c < C; ++c) {
    dst[n * C * H * W + row * W * C + col * C + c] =
        src[n * C * H * W + c * H * W + row * W + col];
  }
}

__global__ void nhwc_to_nchw_kernel_1(const float* __restrict__ src,
                                      float* __restrict__ dst, Shape s) {
  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;
  int n = blockDim.z * blockIdx.z + threadIdx.z;

  // src is NCHW
  // dst is NHWC

  int N = s.N;
  int C = s.C;
  int H = s.H;
  int W = s.W;

  if (row >= H || col >= W || n >= N) return;

  for (int c = 0; c < C; ++c) {
    dst[n * C * H * W + c * H * W + row * W + col] =
        src[n * C * H * W + row * W * C + col * C + c];
  }
}

__global__ void nhwc_to_nchw_kernel_2(const float* __restrict__ src,
                                      float* __restrict__ dst, Shape s) {
  const size_t S = s.H * s.W;
  const size_t C = s.C;

  const size_t i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i >= s.N * C * S) return;

  // i represents NCHW index, meaning NCP
  // i = nCS + cS + p;

  const size_t n = i / (C * S);
  const size_t remaining = i % (C * S);
  const size_t c = remaining / S;
  const size_t p = remaining % S;

  dst[i] = src[n * S * C + p * C + c];
}

__global__ void nchw_to_nhwc_kernel_2(const float* __restrict__ src,
                                      float* __restrict__ dst, Shape s) {
  const size_t S = s.H * s.W;
  const size_t C = s.C;

  const size_t i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i >= s.N * C * S) return;

  // i represents NCHW index, meaning NCP
  // i = nCS + cS + p;

  const size_t n = i / (C * S);
  const size_t remaining = i % (C * S);
  const size_t c = remaining / S;
  const size_t p = remaining % S;

  dst[n * S * C + p * C + c] = src[i];
}

__global__ void nhwc_to_nchw_kernel_3(const float* __restrict__ src,
                                      float* __restrict__ dst, Shape s) {
  const size_t S = s.H * s.W;
  const size_t C = s.C;
  const size_t size = s.N * C * S;

  const size_t i = blockDim.x * blockIdx.x + threadIdx.x;
  const size_t x = threadIdx.x % TILE_SIZE;
  const size_t y = threadIdx.y / TILE_SIZE;

  if (i >= size) return;

  __shared__ float shmem[TILE_SIZE][TILE_SIZE + 1];

  const size_t n = i / (C * S);
  const size_t remaining = i % (C * S);
  const size_t c = remaining / S;
  const size_t p = remaining % S;

  shmem[y][x] = src[n * S * C + p * C + c];
  __syncthreads();

  dst[i] = shmem[x][y];

}

// ---------------------------------------------------------------------------
// TODO: pick the launch configuration that matches your kernels.
// ---------------------------------------------------------------------------
void nchw_to_nhwc_1(const float* d_src, float* d_dst, const Shape& s) {
  dim3 block(32, 4);
  dim3 grid((unsigned)((s.W + block.x - 1) / block.x),
            (unsigned)((s.H + block.y - 1) / block.y),
            (unsigned)((s.N + block.z - 1) / block.z));
  nchw_to_nhwc_kernel_1<<<grid, block>>>(d_src, d_dst, s);
}

void nchw_to_nhwc_2(const float* d_src, float* d_dst, const Shape& s) {
  dim3 block(256);
  dim3 grid((unsigned)((s.size() + block.x - 1) / block.x));
  nchw_to_nhwc_kernel_2<<<grid, block>>>(d_src, d_dst, s);
}

void nhwc_to_nchw_1(const float* d_src, float* d_dst, const Shape& s) {
  dim3 block(32, 4);
  dim3 grid((unsigned)((s.W + block.x - 1) / block.x),
            (unsigned)((s.H + block.y - 1) / block.y),
            (unsigned)((s.N + block.z - 1) / block.z));
  nhwc_to_nchw_kernel_1<<<grid, block>>>(d_src, d_dst, s);
}

void nhwc_to_nchw_2(const float* d_src, float* d_dst, const Shape& s) {
  dim3 block(256);
  dim3 grid((unsigned)((s.size() + block.x - 1) / block.x));
  nhwc_to_nchw_kernel_2<<<grid, block>>>(d_src, d_dst, s);
}

void nhwc_to_nchw_3(const float* d_src, float* d_dst, const Shape& s) {
  dim3 block(256);
  dim3 grid((unsigned)((s.size() + block.x - 1) / block.x));
  nhwc_to_nchw_kernel_3<<<grid, block>>>(d_src, d_dst, s);
}

// One entry per launcher, so main can check and time them all the same way.
struct Variant {
  const char* name;
  void (*launch)(const float* d_src, float* d_dst, const Shape& s);
};

// ---------------------------------------------------------------------------
// CPU reference + verification
// ---------------------------------------------------------------------------
static size_t idx_nchw(const Shape& s, int n, int c, int h, int w) {
  return ((size_t(n) * s.C + c) * s.H + h) * s.W + w;
}
static size_t idx_nhwc(const Shape& s, int n, int c, int h, int w) {
  return ((size_t(n) * s.H + h) * s.W + w) * s.C + c;
}

static void reference_nchw_to_nhwc(const float* src, float* dst,
                                   const Shape& s) {
  for (int n = 0; n < s.N; ++n)
    for (int c = 0; c < s.C; ++c)
      for (int h = 0; h < s.H; ++h)
        for (int w = 0; w < s.W; ++w)
          dst[idx_nhwc(s, n, c, h, w)] = src[idx_nchw(s, n, c, h, w)];
}

// Returns the number of mismatches (prints the first few).
static size_t check_equal(const float* want, const float* got, size_t count) {
  size_t bad = 0;
  for (size_t i = 0; i < count; ++i)
    if (want[i] != got[i] && bad++ < 5)
      std::printf("  mismatch at %zu: want %f got %f\n", i, want[i], got[i]);
  return bad;
}

// Average milliseconds per launch over `iters` runs (after one warm-up).
template <typename F>
static float time_ms(F&& fn, int iters = 50) {
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  fn();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return ms / iters;
}

int main(int argc, char** argv) {
  Shape s{8, 64, 56, 56};
  if (argc == 5) {
    s = {std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]),
         std::atoi(argv[4])};
  } else if (argc != 1) {
    std::fprintf(stderr, "usage: %s [N C H W]\n", argv[0]);
    return 1;
  }
  const size_t count = s.size();
  const size_t bytes = count * sizeof(float);
  std::printf("Shape N=%d C=%d H=%d W=%d (%zu elements)\n", s.N, s.C, s.H, s.W,
              count);

  // Host data
  std::vector<float> h_nchw(count), h_ref(count), h_out(count);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (auto& v : h_nchw) v = dist(rng);
  reference_nchw_to_nhwc(h_nchw.data(), h_ref.data(), s);

  // Device buffers
  float *d_nchw, *d_nhwc, *d_back;
  CUDA_CHECK(cudaMalloc(&d_nchw, bytes));
  CUDA_CHECK(cudaMalloc(&d_nhwc, bytes));
  CUDA_CHECK(cudaMalloc(&d_back, bytes));
  CUDA_CHECK(cudaMemcpy(d_nchw, h_nchw.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_nhwc, 0, bytes));
  CUDA_CHECK(cudaMemset(d_back, 0, bytes));

  // A copy of the reference NHWC tensor on the device, so every NHWC -> NCHW
  // variant starts from known-good input (not from a forward kernel's output).
  float* d_nhwc_ref;
  CUDA_CHECK(cudaMalloc(&d_nhwc_ref, bytes));
  CUDA_CHECK(
      cudaMemcpy(d_nhwc_ref, h_ref.data(), bytes, cudaMemcpyHostToDevice));

  // Add new variants here.
  const Variant to_nhwc[] = {
      {"nchw_to_nhwc_1", nchw_to_nhwc_1},
      {"nchw_to_nhwc_2", nchw_to_nhwc_2},
  };
  const Variant to_nchw[] = {
      {"nhwc_to_nchw_1", nhwc_to_nchw_1},
      {"nhwc_to_nchw_2", nhwc_to_nchw_2},
      {"nhwc_to_nchw_3", nhwc_to_nchw_3},
  };

  // Performance: each element is read once and written once. The
  // device-to-device memcpy is the bandwidth ceiling to compare against.
  const double moved = 2.0 * bytes;
  float t0 = time_ms([&] {
    CUDA_CHECK(cudaMemcpy(d_back, d_nchw, bytes, cudaMemcpyDeviceToDevice));
  });
  std::printf("\n%-16s %-6s %10s %10s\n", "variant", "check", "ms", "GB/s");
  std::printf("%-16s %-6s %10.3f %10.2f\n", "memcpy D2D", "-", t0,
              moved / (t0 * 1e6));

  size_t failures = 0;
  auto run = [&](const Variant& v, const float* d_src, float* d_dst,
                 const float* h_want) {
    // Clear the output so a variant can't pass on a previous one's result.
    CUDA_CHECK(cudaMemset(d_dst, 0, bytes));
    v.launch(d_src, d_dst, s);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_dst, bytes, cudaMemcpyDeviceToHost));
    size_t bad = check_equal(h_want, h_out.data(), count);
    failures += bad ? 1 : 0;

    float t = time_ms([&] { v.launch(d_src, d_dst, s); });
    std::printf("%-16s %-6s %10.3f %10.2f\n", v.name, bad ? "FAIL" : "PASS", t,
                moved / (t * 1e6));
  };

  for (const auto& v : to_nhwc) run(v, d_nchw, d_nhwc, h_ref.data());
  for (const auto& v : to_nchw) run(v, d_nhwc_ref, d_back, h_nchw.data());

  CUDA_CHECK(cudaFree(d_nchw));
  CUDA_CHECK(cudaFree(d_nhwc));
  CUDA_CHECK(cudaFree(d_back));
  CUDA_CHECK(cudaFree(d_nhwc_ref));
  return failures ? 1 : 0;
}
