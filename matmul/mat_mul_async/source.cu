#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::cerr << "CUDA error " << cudaGetErrorString(err__)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;  \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

// ----------------------------------------------------------------------------
// Config: we assume M, N, K are multiples of BS and 4
// ----------------------------------------------------------------------------
constexpr int BS     = 16;   // tile size (16x16)
constexpr int STAGES = 2;    // double-buffered

// ----------------------------------------------------------------------------
// Async copy: 16 bytes (4 floats) from global to shared
// ----------------------------------------------------------------------------
__device__ __forceinline__ void cp_async_16(uint32_t smem_addr,
                                            const void* gmem_addr)
{
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr),   // 32-bit shared memory address
          "l"(gmem_addr)    // 64-bit global address
    );
}

// Convert shared pointer + float offset to 32-bit shared address
__device__ __forceinline__ uint32_t smem_addr_32(float* base, int float_offset)
{
    return static_cast<uint32_t>(
        __cvta_generic_to_shared(base + float_offset)
    );
}

// ----------------------------------------------------------------------------
// Async GEMM kernel: C = A * B
// A: M x K, B: K x N, C: M x N (row-major)
// Assumes: M, N, K are multiples of BS and 4.
// ----------------------------------------------------------------------------
__global__ void gemm_async_16B(const float* __restrict__ A,
                               const float* __restrict__ B,
                               float* __restrict__ C,
                               int M, int N, int K)
{
    extern __shared__ float shmem[];

    // Layout: [STAGES][BS*BS] for A, then [STAGES][BS*BS] for B
    float* smA = shmem;
    float* smB = shmem + STAGES * BS * BS;

    int tidx = threadIdx.x;
    int tidy = threadIdx.y;

    int blockRow = blockIdx.y * BS;
    int blockCol = blockIdx.x * BS;

    int row = blockRow + tidy;
    int col = blockCol + tidx;

    float acc = 0.0f;

    const int numTiles = K / BS;                 // K must be multiple of BS
    const int lane     = tidy * BS + tidx;       // 0..255
    const int segPerTile = (BS * BS) / 4;        // 16*16/4 = 64 float4 segments

    // --------------------------
    // Preload tile 0 into stage 0
    // --------------------------
    if (lane < segPerTile) {
        int seg      = lane;            // 0..63
        int rowInTile = seg / (BS / 4); // BS/4 = 4 -> 0..15
        int col4     = seg % (BS / 4);  // 0..3
        int colInTileBase = col4 * 4;   // 0,4,8,12

        int aRow = blockRow + rowInTile;
        int aCol = 0 * BS + colInTileBase;          // tile 0 => k=0
        int bRow = 0 * BS + rowInTile;
        int bCol = blockCol + colInTileBase;

        const float* gA = A + aRow * K + aCol;
        const float* gB = B + bRow * N + bCol;

        // Shared offsets in floats
        int smOffA = 0 * BS * BS + rowInTile * BS + colInTileBase;
        int smOffB = 0 * BS * BS + rowInTile * BS + colInTileBase;

        uint32_t sA = smem_addr_32(smA, smOffA);
        uint32_t sB = smem_addr_32(smB, smOffB);

        cp_async_16(sA, gA);
        cp_async_16(sB, gB);
    }

    asm volatile("cp.async.commit_group;\n");
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // --------------------------
    // Main loop over tiles
    // --------------------------
    for (int t = 0; t < numTiles; ++t) {
        int stage = t % STAGES;

        // Preload next tile (t+1) while we compute on tile t
        int next = t + 1;
        if (next < numTiles) {
            int nextStage = next % STAGES;

            if (lane < segPerTile) {
                int seg      = lane;
                int rowInTile = seg / (BS / 4);
                int col4      = seg % (BS / 4);
                int colInTileBase = col4 * 4;

                int aRow = blockRow + rowInTile;
                int aCol = next * BS + colInTileBase;

                int bRow = next * BS + rowInTile;
                int bCol = blockCol + colInTileBase;

                const float* gA = A + aRow * K + aCol;
                const float* gB = B + bRow * N + bCol;

                int smOffA = nextStage * BS * BS + rowInTile * BS + colInTileBase;
                int smOffB = nextStage * BS * BS + rowInTile * BS + colInTileBase;

                uint32_t sA = smem_addr_32(smA, smOffA);
                uint32_t sB = smem_addr_32(smB, smOffB);

                cp_async_16(sA, gA);
                cp_async_16(sB, gB);
            }

            asm volatile("cp.async.commit_group;\n");
        }

        // Compute on current tile in shared memory
        float* tileA = smA + stage * BS * BS;
        float* tileB = smB + stage * BS * BS;

        // Every thread computes one C element in the block
        #pragma unroll
        for (int k = 0; k < BS; ++k) {
            float a = tileA[tidy * BS + k];
            float b = tileB[k * BS + tidx];
            acc += a * b;
        }

        if (next < numTiles) {
            // Wait for next tile to be ready before using it in next loop
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    // Write C (we assume row,col inside matrix by construction)
    C[row * N + col] = acc;
}

// ----------------------------------------------------------------------------
// CPU reference GEMM: C = A * B
// ----------------------------------------------------------------------------
void gemm_cpu(const float* A,
              const float* B,
              float* C,
              int M, int N, int K)
{
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

double compute_gflops(int M, int N, int K, float ms)
{
    double flops = 2.0 * (double)M * (double)N * (double)K;
    return (flops * 1e-9) / (ms / 1000.0);
}

// ----------------------------------------------------------------------------
// Test harness
// ----------------------------------------------------------------------------
void callMatMul()
{
    // Must be multiples of BS and 4
    int M = 256;
    int N = 256;
    int K = 256;

    std::cout << "M=" << M << " N=" << N << " K=" << K << "\n";

    std::vector<float> hA(M * K);
    std::vector<float> hB(K * N);
    std::vector<float> hC(M * N);
    std::vector<float> hCref(M * N);

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& x : hA) x = dist(rng);
    for (auto& x : hB) x = dist(rng);

    std::cout << "Computing CPU reference...\n";
    auto t0 = std::chrono::high_resolution_clock::now();
    gemm_cpu(hA.data(), hB.data(), hCref.data(), M, N, K);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "CPU time: " << cpu_ms << " ms, "
              << compute_gflops(M, N, K, (float)cpu_ms) << " GFLOP/s\n";

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, M * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(dA, hA.data(), M * K * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), K * N * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC, 0, M * N * sizeof(float)));

    dim3 block(BS, BS);
    dim3 grid(N / BS, M / BS);  // no ceil, we assume exact multiples

    size_t shmemBytes =
        2 * STAGES * BS * BS * sizeof(float); // A + B

    std::cout << "Launching kernel with block=(" << block.x << "," << block.y
              << ") grid=(" << grid.x << "," << grid.y << ") "
              << "shared=" << shmemBytes << " bytes\n";

    // Warmup
    gemm_async_16B<<<grid, block, shmemBytes>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    cudaEventRecord(ev0);
    gemm_async_16B<<<grid, block, shmemBytes>>>(dA, dB, dC, M, N, K);
    cudaEventRecord(ev1);

    CUDA_CHECK(cudaDeviceSynchronize());

    float gpu_ms = 0.0f;
    cudaEventElapsedTime(&gpu_ms, ev0, ev1);
    std::cout << "GPU time: " << gpu_ms << " ms, "
              << compute_gflops(M, N, K, gpu_ms) << " GFLOP/s\n";

    CUDA_CHECK(cudaMemcpy(hC.data(), dC, M * N * sizeof(float),
                          cudaMemcpyDeviceToHost));

    double maxAbs = 0.0, maxRel = 0.0;
    for (int i = 0; i < M * N; ++i) {
        double ref = hCref[i];
        double val = hC[i];
        double absErr = std::fabs(ref - val);
        double relErr = absErr / (std::fabs(ref) + 1e-6);

        if (absErr > maxAbs) maxAbs = absErr;
        if (relErr > maxRel) maxRel = relErr;
    }

    std::cout << "Max Abs Error: " << maxAbs << "\n";
    std::cout << "Max Rel Error: " << maxRel << "\n";

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}
