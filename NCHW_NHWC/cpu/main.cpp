// NCHW <-> NHWC layout conversion (CPU).
//
// Usage: ./nchw_nhwc [N C H W]   (default: 8 64 56 56)
//
// NCHW: element (n, c, h, w) lives at ((n*C + c)*H + h)*W + w
// NHWC: element (n, c, h, w) lives at ((n*H + h)*W + w)*C + c

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Shape {
    int N, C, H, W;
    size_t size() const { return size_t(N) * C * H * W; }
};

// ---------------------------------------------------------------------------
// TODO: implement these.
// ---------------------------------------------------------------------------
void nchw_to_nhwc(const float* src, float* dst, const Shape& s) {
    const size_t N = s.N;
    const size_t C = s.C;
    const size_t H = s.H;
    const size_t W = s.W;

    // src is NCHW
    // dst is NHWC

    for (size_t n = 0; n < N; ++n)
    {
        for (size_t h = 0; h < H; ++h)
        {
            for (size_t c = 0; c < C; ++c)
            {
                for (size_t w = 0; w < W; ++w)
                {
                    dst[n*H*W*C + h*W*C + w*C + c] = src[n*C*H*W + c*H*W + h*W + w];
                }
            }
        }
    }
}

void nhwc_to_nchw_1(const float* src, float* dst, const Shape& s) {
    const size_t N = s.N;
    const size_t C = s.C;
    const size_t H = s.H;
    const size_t W = s.W;

    // src is NCHW
    // dst is NHWC

    for (size_t n = 0; n < N; ++n)
    {
        for (size_t h = 0; h < H; ++h)
        {
            for (size_t c = 0; c < C; ++c)
            {
                for (size_t w = 0; w < W; ++w)
                {
                    dst[n*C*H*W + c*H*W + h*W + w] = src[n*H*W*C + h*W*C + w*C + c];
                }
            }
        }
    }
}

void nhwc_to_nchw_2(const float* src, float* dst, const Shape& s) {
    const size_t S = s.H * s.W;
    const size_t N = s.N;
    const size_t C = s.C;

    // dst is CS
    // src is SC

    for (size_t n = 0; n < N; ++n)
    {
        for (size_t c = 0; c < C; ++c)
        {
            for (size_t p = 0; p < S; ++p)
            {
                dst[c * S + p] = src[p * C + c];
            }
        }

        src += C * S;
        dst += C * S;
    }
}

// ---------------------------------------------------------------------------
// Verification helpers
// ---------------------------------------------------------------------------
static size_t idx_nchw(const Shape& s, int n, int c, int h, int w) {
    return ((size_t(n) * s.C + c) * s.H + h) * s.W + w;
}
static size_t idx_nhwc(const Shape& s, int n, int c, int h, int w) {
    return ((size_t(n) * s.H + h) * s.W + w) * s.C + c;
}

// Returns the number of mismatches (prints the first few).
static size_t check_nhwc(const float* nchw, const float* nhwc, const Shape& s) {
    size_t bad = 0;
    for (int n = 0; n < s.N; ++n)
        for (int c = 0; c < s.C; ++c)
            for (int h = 0; h < s.H; ++h)
                for (int w = 0; w < s.W; ++w) {
                    float want = nchw[idx_nchw(s, n, c, h, w)];
                    float got  = nhwc[idx_nhwc(s, n, c, h, w)];
                    if (want != got && bad++ < 5)
                        std::printf("  mismatch at (n=%d c=%d h=%d w=%d): want %f got %f\n",
                                    n, c, h, w, want, got);
                }
    return bad;
}

static size_t check_equal(const float* a, const float* b, size_t count) {
    size_t bad = 0;
    for (size_t i = 0; i < count; ++i)
        if (a[i] != b[i] && bad++ < 5)
            std::printf("  mismatch at %zu: want %f got %f\n", i, a[i], b[i]);
    return bad;
}

// Average milliseconds per call over `iters` runs (after one warm-up).
template <typename F>
static double time_ms(F&& fn, int iters = 20) {
    fn();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

int main(int argc, char** argv) {
    Shape s{8, 64, 56, 56};
    if (argc == 5) {
        s = {std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4])};
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: %s [N C H W]\n", argv[0]);
        return 1;
    }
    std::printf("Shape N=%d C=%d H=%d W=%d (%zu elements)\n", s.N, s.C, s.H, s.W, s.size());

    std::vector<float> nchw(s.size()), nhwc(s.size(), 0.f), back(s.size(), 0.f);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (auto& v : nchw) v = dist(rng);

    // Correctness
    nchw_to_nhwc(nchw.data(), nhwc.data(), s);
    size_t bad1 = check_nhwc(nchw.data(), nhwc.data(), s);
    std::printf("NCHW -> NHWC: %s\n", bad1 ? "FAIL" : "PASS");

    nhwc_to_nchw_2(nhwc.data(), back.data(), s);
    size_t bad2 = check_equal(nchw.data(), back.data(), s.size());
    std::printf("NHWC -> NCHW: %s\n", bad2 ? "FAIL" : "PASS");

    // Performance (read + write each element once)
    double bytes = 2.0 * s.size() * sizeof(float);
    double t1 = time_ms([&] { nchw_to_nhwc(nchw.data(), nhwc.data(), s); });
    double t2 = time_ms([&] { nhwc_to_nchw_2(nhwc.data(), back.data(), s); });
    std::printf("NCHW -> NHWC: %8.3f ms  %6.2f GB/s\n", t1, bytes / (t1 * 1e6));
    std::printf("NHWC -> NCHW: %8.3f ms  %6.2f GB/s\n", t2, bytes / (t2 * 1e6));

    return (bad1 || bad2) ? 1 : 0;
}
