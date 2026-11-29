#include "gemm_harness.h"

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// error checking
// ---------------------------------------------------------------------------
#define CUDA_CHECK(x)                                                          \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_e));                              \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(x)                                                        \
    do {                                                                       \
        cublasStatus_t _s = (x);                                               \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "cuBLAS error %s:%d: status %d\n", __FILE__,  \
                         __LINE__, (int)_s);                                   \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------
std::vector<GemmKernel>& kernel_registry() {
    static std::vector<GemmKernel> reg;
    return reg;
}
bool register_kernel(GemmKernel k) {
    kernel_registry().push_back(std::move(k));
    return true;
}

// ---------------------------------------------------------------------------
// problem set
// ---------------------------------------------------------------------------
std::vector<GemmProblem> default_problem_set() {
    return {
        // square: the headline "% of cuBLAS" numbers
        {2048, 2048, 2048, "sq2048"},
        {4096, 4096, 4096, "sq4096"},
        {8192, 8192, 8192, "sq8192"},
        // LLM-shaped: rows ~ tokens (batch*seq), then projection shapes.
        // Retune these to whatever block the portfolio should speak to.
        {4096, 14336, 4096, "ffn_up"},     // d_model -> d_ff   (Llama-ish)
        {4096, 4096, 14336, "ffn_down"},   // d_ff    -> d_model
        {4096, 12288, 4096, "qkv_proj"},   // fused QKV
        {8192, 1024, 8192, "tall_skinny"}, // stresses the K-heavy path
    };
}

// ---------------------------------------------------------------------------
// cuBLASLt reference (ground truth + honest ceiling)
//
// We want row-major  C = alpha*A@B + beta*C.  cuBLASLt is column-major, so we
// use the standard "swap" idiom: ask for the column-major product
//   Ccm = Bcm @ Acm   with no transposes, where
//     Bcm = our B's bytes viewed col-major (N x K) = Bᵀ,  ld = N
//     Acm = our A's bytes viewed col-major (K x M) = Aᵀ,  ld = K
//     Ccm = our C's bytes viewed col-major (N x M) = Cᵀ,  ld = N
// Dims become (m=N, n=M, k=K). Fully encapsulated here, so every custom kernel
// still receives clean row-major M,N,K.
//
// The plan (descriptors + heuristic algo) is built once per problem in
// prepare() and reused in launch(), keeping host setup out of the timed loop.
// ---------------------------------------------------------------------------
struct CublasLtRef {
    cublasLtHandle_t handle = nullptr;
    void*  workspace = nullptr;
    size_t workspace_size = 32ull << 20; // 32 MiB

    cublasLtMatmulDesc_t           op   = nullptr;
    cublasLtMatrixLayout_t         lA   = nullptr; // Bcm
    cublasLtMatrixLayout_t         lB   = nullptr; // Acm
    cublasLtMatrixLayout_t         lC   = nullptr; // Ccm
    cublasLtMatmulHeuristicResult_t heur{};

    CublasLtRef() {
        CUBLAS_CHECK(cublasLtCreate(&handle));
        CUDA_CHECK(cudaMalloc(&workspace, workspace_size));
    }
    ~CublasLtRef() {
        destroy_plan();
        if (workspace) cudaFree(workspace);
        if (handle) cublasLtDestroy(handle);
    }

    void destroy_plan() {
        if (lC) { cublasLtMatrixLayoutDestroy(lC); lC = nullptr; }
        if (lB) { cublasLtMatrixLayoutDestroy(lB); lB = nullptr; }
        if (lA) { cublasLtMatrixLayoutDestroy(lA); lA = nullptr; }
        if (op) { cublasLtMatmulDescDestroy(op);   op = nullptr; }
    }

    void prepare(int M, int N, int K) {
        destroy_plan();

        CUBLAS_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t no = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            op, CUBLASLT_MATMUL_DESC_TRANSA, &no, sizeof(no)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            op, CUBLASLT_MATMUL_DESC_TRANSB, &no, sizeof(no)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_16F, N, K, N)); // Bcm
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_16F, K, M, K)); // Acm
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_16F, N, M, N)); // Ccm

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_size, sizeof(workspace_size)));

        int returned = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            handle, op, lA, lB, lC, lC, pref, 1, &heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            std::fprintf(stderr, "cuBLASLt: no algo for %dx%dx%d\n", M, N, K);
            std::exit(1);
        }
    }

    void launch(const half* A, const half* B, half* C,
                float alpha, float beta, cudaStream_t stream) {
        CUBLAS_CHECK(cublasLtMatmul(
            handle, op, &alpha,
            B, lA,            // Lt "A" = our B
            A, lB,            // Lt "B" = our A
            &beta,
            C, lC,            // Lt "C"
            C, lC,            // Lt "D" (output, in-place)
            &heur.algo, workspace, workspace_size, stream));
    }
};

// ---------------------------------------------------------------------------
// timing: per-iteration CUDA events, warmup discarded, median reported
// ---------------------------------------------------------------------------
struct Timing {
    double median_ms;
    double min_ms;
};

static Timing time_op(const std::function<void(cudaStream_t)>& op,
                      cudaStream_t stream, int warmup, int iters) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));

    for (int i = 0; i < warmup; ++i) op(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> ms(iters);
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(s, stream));
        op(stream);
        CUDA_CHECK(cudaEventRecord(e, stream));
        CUDA_CHECK(cudaEventSynchronize(e));
        CUDA_CHECK(cudaEventElapsedTime(&ms[i], s, e));
    }
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));

    std::sort(ms.begin(), ms.end());
    return {ms[iters / 2], ms.front()};
}

// ---------------------------------------------------------------------------
// verification vs reference output (relative Frobenius norm)
// FP16-output GEMM carries ~2^-11 ≈ 5e-4 relative rounding even when correct,
// so we gate on a relative norm, not bitwise equality.
// ---------------------------------------------------------------------------
struct Verify {
    double rel_fro;
    double max_abs;
    bool   ok;
};

static Verify verify(const half* d_ref, const half* d_test,
                     int M, int N, double tol) {
    size_t n = (size_t)M * N;
    std::vector<half> hr(n), ht(n);
    CUDA_CHECK(cudaMemcpy(hr.data(), d_ref, n * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ht.data(), d_test, n * sizeof(half), cudaMemcpyDeviceToHost));

    double num = 0.0, den = 0.0, maxa = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = __half2float(hr[i]);
        double t = __half2float(ht[i]);
        double d = r - t;
        num  += d * d;
        den  += r * r;
        maxa  = std::max(maxa, std::fabs(d));
    }
    double rel = std::sqrt(num / (den + 1e-30));
    return {rel, maxa, rel < tol};
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static void fill_random(std::vector<half>& v, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    for (auto& x : v) x = __float2half(d(gen));
}

static double tflops_of(int M, int N, int K, double ms) {
    double flops = 2.0 * (double)M * (double)N * (double)K;
    return flops / (ms * 1e-3) / 1e12;
}

// ---------------------------------------------------------------------------
// driver
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    int    warmup = 10;
    int    iters  = 100;
    double tol    = 2e-2;
    std::string kernel_filter; // substring; empty = all
    std::string tag_filter;    // substring; empty = all

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--warmup") warmup = std::atoi(next().c_str());
        else if (a == "--iters") iters = std::atoi(next().c_str());
        else if (a == "--tol") tol = std::atof(next().c_str());
        else if (a == "--kernel") kernel_filter = next();
        else if (a == "--tag") tag_filter = next();
        else {
            std::fprintf(stderr,
                "usage: %s [--warmup N] [--iters N] [--tol F] "
                "[--kernel substr] [--tag substr]\n", argv[0]);
            return 1;
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device: %s  (sm_%d%d)  iters=%d warmup=%d tol=%.1e\n\n",
                prop.name, prop.major, prop.minor, iters, warmup, tol);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    CublasLtRef ref;
    const float alpha = 1.0f, beta = 0.0f;

    for (const auto& p : default_problem_set()) {
        if (!tag_filter.empty() && p.tag.find(tag_filter) == std::string::npos)
            continue;

        const int M = p.M, N = p.N, K = p.K;
        size_t aN = (size_t)M * K, bN = (size_t)K * N, cN = (size_t)M * N;

        std::vector<half> hA(aN), hB(bN);
        fill_random(hA, 1234u);
        fill_random(hB, 5678u);

        half *dA, *dB, *dCref, *dCtest;
        CUDA_CHECK(cudaMalloc(&dA, aN * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dB, bN * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dCref, cN * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dCtest, cN * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), aN * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bN * sizeof(half), cudaMemcpyHostToDevice));

        // reference: build plan, materialize ground-truth output, then time it
        ref.prepare(M, N, K);
        ref.launch(dA, dB, dCref, alpha, beta, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        Timing rt = time_op(
            [&](cudaStream_t s) { ref.launch(dA, dB, dCref, alpha, beta, s); },
            stream, warmup, iters);
        double ref_tflops = tflops_of(M, N, K, rt.median_ms);

        std::printf("[%-11s] %5d x %5d x %5d\n", p.tag.c_str(), M, N, K);
        std::printf("  %-14s  %8.3f ms  %8.2f TFLOP/s   (reference)\n",
                    "cuBLASLt", rt.median_ms, ref_tflops);

        for (const auto& k : kernel_registry()) {
            if (!kernel_filter.empty() &&
                k.name.find(kernel_filter) == std::string::npos)
                continue;

            CUDA_CHECK(cudaMemset(dCtest, 0, cN * sizeof(half)));
            k.run(dA, dB, dCtest, M, N, K, alpha, beta, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            Verify v = verify(dCref, dCtest, M, N, tol);
            Timing t = time_op(
                [&](cudaStream_t s) {
                    k.run(dA, dB, dCtest, M, N, K, alpha, beta, s);
                },
                stream, warmup, iters);
            double kt = tflops_of(M, N, K, t.median_ms);

            std::printf("  %-14s  %8.3f ms  %8.2f TFLOP/s   %6.1f%% of cuBLAS   "
                        "[%s rel_fro=%.2e]\n",
                        k.name.c_str(), t.median_ms, kt,
                        100.0 * kt / ref_tflops,
                        v.ok ? "PASS" : "FAIL", v.rel_fro);
        }
        std::printf("\n");

        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dCref));
        CUDA_CHECK(cudaFree(dCtest));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
