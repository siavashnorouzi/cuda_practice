#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        const cudaError_t error = (call);                                     \
        if (error != cudaSuccess) {                                          \
            std::cerr << #call << ": " << cudaGetErrorString(error) << '\n';  \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (false)

constexpr int M = 32; // Rows of A and C.
constexpr int K = 16; // Columns of A / rows of B.
constexpr int N = 48; // Columns of B and C.
constexpr int Tile = 16;
static_assert(M % Tile == 0 && N % Tile == 0 && K == Tile,
              "This kernel uses full tiles and exactly one K tile.");

// Compute C[M,N] = A[M,K] * B[K,N], all stored in row-major order.
// Each block contains ONE WARP that cooperatively computes one 16 x 16 C tile.
// Every lane must execute every WMMA call below; do not put them inside
// an `if (threadIdx.x == 0)` or any condition that excludes some lanes.
__global__ void tensor_matmul(const half* a, const half* b, float* c) {
    using namespace nvcuda;

    // A: [32,16], B: [16,48], C: [32,48], all row-major.
    const int row = blockIdx.y * Tile;
    const int col = blockIdx.x * Tile;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_tile;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_tile;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_tile;

    wmma::fill_fragment(c_tile, 0.0f);

    wmma::load_matrix_sync(a_tile, a + row * K, K);
    wmma::load_matrix_sync(b_tile, b + col, N);

    wmma::mma_sync(c_tile, a_tile, b_tile, c_tile);

    wmma::store_matrix_sync(c + row * N + col, c_tile, N, wmma::mem_row_major);
}

void print_corner(const char* name, const float* matrix) {
    std::cout << name << " (top-left 4 x 4):\n";
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col)
            std::cout << std::setw(9) << matrix[row * N + col];
        std::cout << '\n';
    }
}

int main() {
    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    if (device.major < 7) {
        std::cerr << "This example needs a GPU with Tensor Cores (SM 70+).\n";
        return EXIT_FAILURE;
    }
    std::cout << "GPU: " << device.name << "\nC[" << M << "," << N << "] = A[" << M << "," << K
              << "] * B[" << K << "," << N << "]\n";

    half a[M * K], b[K * N];
    float result[M * N]{}, reference[M * N]{};
    // Initialize each input using its own shape and row stride.
    for (int row = 0; row < M; ++row)
        for (int k = 0; k < K; ++k)
            a[row * K + k] = __float2half(float((row + k) % 3 - 1));

    for (int k = 0; k < K; ++k)
        for (int col = 0; col < N; ++col)
            b[k * N + col] = __float2half(float((k * 2 + col) % 5 - 2));

    // Ordinary CPU matmul: each output is one row dotted with one column.
    for (int row = 0; row < M; ++row)
        for (int col = 0; col < N; ++col)
            for (int k = 0; k < K; ++k)
                reference[row * N + col] +=
                    __half2float(a[row * K + k]) * __half2float(b[k * N + col]);

    half *device_a = nullptr, *device_b = nullptr;
    float* device_c = nullptr;
    // cudaMalloc supplies the alignment required by WMMA (at least 32 bytes).
    CUDA_CHECK(cudaMalloc(&device_a, sizeof(a)));
    CUDA_CHECK(cudaMalloc(&device_b, sizeof(b)));
    CUDA_CHECK(cudaMalloc(&device_c, sizeof(result)));
    CUDA_CHECK(cudaMemcpy(device_a, a, sizeof(a), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b, b, sizeof(b), cudaMemcpyHostToDevice));

    dim3 grid(N / Tile, M / Tile); // Three tile columns, two tile rows.
    tensor_matmul<<<grid, 32>>>(device_a, device_b, device_c); // One warp per block; six warps total.
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, device_c, sizeof(result), cudaMemcpyDeviceToHost));

    bool passed = true;
    float max_error = 0.0f;
    for (int i = 0; i < M * N; ++i) {
        const float error = std::fabs(result[i] - reference[i]);
        max_error = std::max(max_error, error);
        if (!std::isfinite(result[i]) || error > 1e-3f)
            passed = false;
    }
    print_corner("GPU result", result);
    print_corner("CPU reference", reference);
    std::cout << "Maximum absolute error: " << max_error << '\n'
              << (passed ? "PASS" : "FAIL") << ": checked all " << M * N << " outputs\n";

    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_c));
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
