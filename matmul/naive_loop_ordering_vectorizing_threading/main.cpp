#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

void matmul(const float* __restrict A, const float* __restrict B, float* __restrict C, int M, int N, int K)
{
    // A: M x K
    // B: K x N
    // C: M x N

    // Assuming A, B, and C are allocated
    // Assuming C is initialized to zero

    const size_t Ms = M, Ns = N, Ks = K;
    for (size_t m = 0; m < Ms; ++m)
    {
        float* Crow = C + m * Ns;
        const float* Arow = A + m * Ks;
        std::fill(Crow, Crow + Ns, 0.0f);
        for (size_t k = 0; k < Ks; ++k)
        {
            const float a = Arow[k];
            const float* Brow = B + k * Ns;
            for (size_t n = 0; n < Ns; ++n)
            {
                Crow[n] += a * Brow[n];
            }
        }
    }
}

template <size_t MB, size_t NB, size_t KB>
void matmul_tiled(const float* __restrict A, const float* __restrict B, float* __restrict C, int M, int N, int K)
{
    // A: M x K
    // B: K x N
    // C: M x N

    // Assuming A, B, and C are allocated
    // Assuming C is initialized to zero

    const size_t Ms = M, Ns = N, Ks = K;
    std::fill(C, C + Ms * Ns, 0.0f);
    for (size_t m0 = 0; m0 < Ms; m0 += MB)
    {
        for (size_t k0 = 0; k0 < Ks; k0 += KB)
        {
            for (size_t n0 = 0; n0 < Ns; n0 += NB)
            {
                const size_t m1 = std::min(Ms, m0 + MB);
                for (size_t m = m0; m < m1; ++m)
                {
                    float* Crow = C + m * Ns;
                    const float* Arow = A + m * Ks;
                    const size_t k1 = std::min(Ks, k0 + KB);
                    for (size_t k = k0; k < k1; ++k)
                    {
                        const float a = Arow[k];
                        const float* Brow = B + k * Ns;
                        const size_t n1 = std::min(Ns, n0 + NB);
                        for (size_t n = n0; n < n1; ++n)
                        {
                            Crow[n] += a * Brow[n];
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

// Reference implementation: accumulates in double so it's a trustworthy oracle.
static void matmul_ref(const float* A, const float* B, float* C, int M, int N, int K)
{
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
        {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += static_cast<double>(A[m * K + k]) * B[k * N + n];
            C[m * N + n] = static_cast<float>(acc);
        }
}

static void fill_random(std::vector<float>& v, std::mt19937& rng)
{
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : v) x = dist(rng);
}

// Relative tolerance scaled by K, since float error grows with the reduction length.
static bool check(const std::vector<float>& got, const std::vector<float>& want, int K)
{
    const float tol = 1e-5f * K + 1e-5f;
    for (size_t i = 0; i < got.size(); ++i)
    {
        const float diff = std::fabs(got[i] - want[i]);
        if (diff > tol * std::max(1.0f, std::fabs(want[i])))
        {
            std::cerr << "  mismatch at " << i << ": got " << got[i]
                      << ", want " << want[i] << " (diff " << diff << ")\n";
            return false;
        }
    }
    return true;
}

using MatmulFn = void (*)(const float*, const float*, float*, int, int, int);

struct Kernel
{
    const char* name;
    MatmulFn fn;
};

// Returns true on pass. If bench_iters > 0, also reports timing and GFLOP/s.
static bool run_case(const Kernel& kernel, int M, int N, int K, int bench_iters, std::mt19937& rng)
{
    std::vector<float> A(static_cast<size_t>(M) * K);
    std::vector<float> B(static_cast<size_t>(K) * N);
    std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> C_ref(static_cast<size_t>(M) * N, 0.0f);
    fill_random(A, rng);
    fill_random(B, rng);

    matmul_ref(A.data(), B.data(), C_ref.data(), M, N, K);
    kernel.fn(A.data(), B.data(), C.data(), M, N, K);

    const bool ok = check(C, C_ref, K);
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << kernel.name << "  "
              << "M=" << M << " N=" << N << " K=" << K;

    if (ok && bench_iters > 0)
    {
        using clock = std::chrono::steady_clock;
        double best_ms = 1e30;
        for (int it = 0; it < bench_iters; ++it)
        {
            std::fill(C.begin(), C.end(), 0.0f);  // matmul assumes C starts zeroed
            const auto t0 = clock::now();
            kernel.fn(A.data(), B.data(), C.data(), M, N, K);
            const auto t1 = clock::now();
            best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double gflops = 2.0 * M * N * K / (best_ms * 1e6);
        std::cout << "  best " << best_ms << " ms, " << gflops << " GFLOP/s";
    }
    std::cout << "\n";
    return ok;
}

int main(int argc, char** argv)
{
    bool all_ok = true;

    const Kernel kernels[] = {
        {"matmul", matmul},
        {"matmul_tiled<64,64,64>", matmul_tiled<64, 64, 64>},
    };

    // Correctness: edge cases, non-square shapes, and sizes that aren't
    // multiples of typical vector widths / tile sizes.
    const int shapes[][3] = {
        {1, 1, 1},   {1, 7, 1},   {7, 1, 1},   {1, 1, 9},
        {2, 3, 4},   {3, 5, 7},   {16, 16, 16}, {17, 31, 13},
        {64, 1, 64}, {1, 64, 64}, {33, 65, 129},
    };
    // Benchmark: square size from argv (default 512).
    const int n = argc > 1 ? std::atoi(argv[1]) : 512;

    for (const auto& kernel : kernels)
    {
        // Same seed per kernel so every kernel sees identical inputs.
        std::mt19937 rng(42);

        std::cout << "== Correctness: " << kernel.name << " ==\n";
        for (const auto& s : shapes)
            all_ok &= run_case(kernel, s[0], s[1], s[2], 0, rng);

        std::cout << "\n== Benchmark: " << kernel.name << " ==\n";
        all_ok &= run_case(kernel, n, n, n, 5, rng);
        std::cout << "\n";
    }

    std::cout << (all_ok ? "\nAll tests passed.\n" : "\nSome tests FAILED.\n");
    return all_ok ? 0 : 1;
}
