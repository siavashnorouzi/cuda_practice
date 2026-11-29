#include "source.cuh"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <stdexcept>

#define BLOCK_SIZE 16

#define CUDA_CHECK(call)       \
	do                           \
	{                            \
		cudaError_t err = call;    \
		if (err != cudaSuccess)    \
		{                          \
			std::cerr << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
			exit(1);                 \
		}                          \
	} while (0)

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 16 // tile size for C (16x16)
#endif

// We’ll have each thread compute a 2x2 output tile in registers.
// So we only need (BLOCK_SIZE / 2) x (BLOCK_SIZE / 2) threads per block.
#define THREADS_PER_DIM (BLOCK_SIZE / 2)

// A: M x K
// B: K x N
// C: M x N
#include <cuda_runtime.h>
#include <cstdio>

constexpr int WARP_SIZE = 32;

// Same generic topology as MMVQ:
template<int N>
__host__ __device__ constexpr int get_nwarps() {
    if constexpr (N <= 4) {
        return 4;
    } else if constexpr (N <= 8) {
        return 2;
    } else {
        return 1;
    }
}

template<int N>
__host__ __device__ constexpr int get_rows_per_block() {
    if constexpr (N == 1) {
        return 1;
    } else {
        return 2;
    }
}

// Important: XOR shuffle gives the completed sum to EVERY lane,
// which is how MMVQ can later let lane i write row i.
__device__ __forceinline__
float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset);
    }
    return x;
}


// A: [M, K]
// B: [K, N]
// C: [M, N]
//
// N is intentionally compile-time, like ncols_dst in MMVQ.
template<int N, int NWarps = get_nwarps<N>()>
__global__ void matmul_mmvq_style(
    const float *__restrict__ A,
    const float *__restrict__ B,
    float       *__restrict__ C,
    int M,
    int K)
{
    constexpr int nwarps = NWarps;
    static_assert(nwarps == 2 || nwarps == 4, "test supports 2 or 4 warps");
    constexpr int rows_per_cuda_block = get_rows_per_block<N>();

    // Exactly the MMVQ-style thread organization:
    //
    // threadIdx.x = lane
    // threadIdx.y = warp
    //
    // blockDim = (32, nwarps)
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int tid = WARP_SIZE * warp + lane;

    // This CUDA block produces rows_per_cuda_block rows of C.
    const int row0 = rows_per_cuda_block * blockIdx.x;

    // Same conceptual layout as MMVQ:
    //
    //     tmp[column][row]
    //
    // Every thread has its OWN private partial sums.
    float tmp[N][rows_per_cuda_block] = {{0.0f}};


    // ============================================================
    // K DIMENSION PARTITION
    // ============================================================
    //
    // MMVQ does something conceptually like:
    //
    //   kbx = function(tid);
    //   kbx += blocks_per_iter;
    //
    // Here there is no quantization, so each thread simply owns
    //
    //   k = tid,
    //       tid + total_threads,
    //       tid + 2*total_threads,
    //       ...
    //
    constexpr int threads_per_block = nwarps * WARP_SIZE;
    __shared__ float shmem[N][rows_per_cuda_block][nwarps];

    // Each thread accumulating subsums for all cells inside the block
    for (int k = tid; k < K; k += threads_per_block)
    {
        for (int m = row0; m < row0 + rows_per_cuda_block; ++m)
        {
            if (m < M)
            {
                for (int n = 0; n < N; ++n)
                {
                    tmp[n][m - row0] += A[m * K + k] * B[k * N + n];
                }
            }
        }
    }

    float warp_sum = 0.0f;

    // shmem collecting each subsum
    for (int n = 0; n < N; ++n)
    {
        for (int row = 0; row < rows_per_cuda_block; ++row)
        {
            warp_sum = tmp[n][row];
            for (int offset = 16; offset > 0; offset /= 2)
            {
                warp_sum += __shfl_down_sync(0xffffffff, warp_sum, offset);
            }

            if (lane == 0)
            {
                shmem[n][row][warp] = warp_sum;
            }
        }
    }
    
    __syncthreads();

    for (int n = 0; n < N; ++n)
    {
        for (int r = 0; r < rows_per_cuda_block; ++r)
        {
            const int row = r + row0;
            if (row < M)
            {
                float sum = 0.0f;
                if (lane == 0 && warp == 0)
                {
                    for (int w = 0; w < nwarps; ++w)
                    {
                        sum += shmem[n][row - row0][w];
                    }
                    C[row * N + n] = sum;
                }
            }
        }
    }
}

template<int N, int NWarps = get_nwarps<N>()>
void launch_matmul(
    const float *A,
    const float *B,
    float *C,
    int M,
    int K,
    cudaStream_t stream = 0)
{
    constexpr int nwarps = NWarps;
    static_assert(nwarps == 2 || nwarps == 4, "test supports 2 or 4 warps");
    constexpr int rows_per_block = get_rows_per_block<N>();

    dim3 block(
        WARP_SIZE,   // threadIdx.x = lane
        nwarps       // threadIdx.y = warp
    );

    dim3 grid(
        (M + rows_per_block - 1) / rows_per_block
    );

    matmul_mmvq_style<N, NWarps>
        <<<grid, block, 0, stream>>>(A, B, C, M, K);
}

// Simple CPU reference GEMM: C = A * B
void gemm_cpu(const std::vector<float> &A,
							const std::vector<float> &B,
							std::vector<float> &C,
							int M, int N, int K)
{
	for (int i = 0; i < M; ++i)
	{
		for (int j = 0; j < N; ++j)
		{
			float acc = 0.0f;
			for (int k = 0; k < K; ++k)
			{
				acc += A[i * K + k] * B[k * N + j];
			}
			C[i * N + j] = acc;
		}
	}
}

__global__ void MatMulKernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M, int N, int P)
{
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= P) {
        return;
    }

    float acc = 0.0f;
    for (int k = 0; k < N; ++k) {
        acc += A[row * N + k] * B[k * P + col];
    }
    C[row * P + col] = acc;
}


// Host-only test helpers. No kernel arithmetic or reduction changes above.
static uint32_t bits(float x) {
    uint32_t u; std::memcpy(&u, &x, sizeof u); return u;
}
static uint32_t ordered(float x) {
    uint32_t u = bits(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static uint64_t ulps(float a, float b) {
    uint32_t x = ordered(a), y = ordered(b);
    return x > y ? uint64_t(x) - y : uint64_t(y) - x;
}
struct DeviceBuffer {
    float *p = nullptr;
    explicit DeviceBuffer(size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(float))); }
    ~DeviceBuffer() { cudaFree(p); }
};
// Integer mapping avoids implementation-dependent uniform_real_distribution.
static float sample(std::mt19937 &rng) {
    return (int32_t(rng() >> 8) - 8388608) * 0x1p-23f;
}

template<int SerialWarps, int BatchWarps>
static bool run_config(const char *name, int M, int K, unsigned seed,
                       const char *pattern, const std::vector<float> &A,
                       const std::vector<float> &B, const std::vector<double> &ref,
                       const std::vector<double> &sumabs) {
    DeviceBuffer da(A.size()), db(B.size()), dc(size_t(M)*5),
                 packed(size_t(K)*5), ds(size_t(M)*5);
    std::vector<float> columns(size_t(K)*5), serial(size_t(M)*5), batch(size_t(M)*5), raw(size_t(M)*5);
    for (int n=0;n<5;++n) for (int k=0;k<K;++k) columns[size_t(n)*K+k]=B[size_t(k)*5+n];
    CUDA_CHECK(cudaMemcpy(da.p,A.data(),A.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.p,B.data(),B.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(packed.p,columns.data(),columns.size()*sizeof(float),cudaMemcpyHostToDevice));
    for(int n=0;n<5;++n) {
        launch_matmul<1,SerialWarps>(da.p,packed.p+size_t(n)*K,ds.p+size_t(n)*M,M,K);
        CUDA_CHECK(cudaGetLastError());
    }
    launch_matmul<5,BatchWarps>(da.p,db.p,dc.p,M,K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(raw.data(),ds.p,raw.size()*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(batch.data(),dc.p,batch.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for(int m=0;m<M;++m) for(int n=0;n<5;++n) serial[size_t(m)*5+n]=raw[size_t(n)*M+m];
    size_t mismatches=0, badserial=0, badbatch=0;
    double maxabs=0, maxrel=0, cpu_s=0, cpu_b=0;
    uint64_t maxulp=0;
    for(size_t i=0;i<batch.size();++i) {
        float a=serial[i], b=batch[i];
        double diff=std::abs(double(a)-b), denom=std::max(std::abs(double(a)),std::abs(double(b)));
        maxabs=std::max(maxabs,diff);
        maxrel=std::max(maxrel,denom==0 ? 0 : diff/denom);
        if(std::isfinite(a) && std::isfinite(b)) maxulp=std::max(maxulp,ulps(a,b));
        // Condition-aware tolerance remains meaningful for nearly cancelling dots.
        double tol=1e-6 + 2e-6*sumabs[i];
        double es=std::abs(double(a)-ref[i]), eb=std::abs(double(b)-ref[i]);
        cpu_s=std::max(cpu_s,es); cpu_b=std::max(cpu_b,eb);
        badserial+=!std::isfinite(a)||es>tol; badbatch+=!std::isfinite(b)||eb>tol;
        if(bits(a)!=bits(b)) {
            if(mismatches<10) {
                std::cout << "MISMATCH " << name << " M=" << M << " K=" << K << " seed=" << seed << " pattern=" << pattern
                          << " (" << i/5 << "," << i%5 << ") serial=" << std::setprecision(9) << a
                          << " batch=" << b << " bits=0x" << std::hex << std::setw(8) << std::setfill('0') << bits(a)
                          << "/0x" << std::setw(8) << bits(b) << std::dec << std::setfill(' ')
                          << " ulp=" << ulps(a,b) << "\n";
            }
            ++mismatches;
        }
    }
    std::cout << std::setprecision(12) << "RESULT," << name << ',' << M << ',' << K << ',' << seed << ',' << pattern
              << ',' << mismatches << ',' << batch.size() << ',' << maxabs << ',' << maxrel << ',' << maxulp
              << ',' << badserial << ',' << badbatch << ',' << cpu_s << ',' << cpu_b << '\n';
    return badserial==0 && badbatch==0;
}

void callMatMul() {
    cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    std::cout << "GPU: " << prop.name << " SM " << prop.major << prop.minor << '\n'
              << "Relative error: abs(serial-batch)/max(abs(serial),abs(batch)); both zero => 0.\n"
              << "CPU tolerance: abs(error) <= 1e-6 + 2e-6 * sum(abs(A*B)), double products/sums.\n"
              << "RESULT,config,M,K,seed,pattern,mismatches,elements,max_abs,max_rel,max_ulp,cpu_serial_fail,cpu_batch_fail,cpu_serial_max_abs,cpu_batch_max_abs\n";
    bool ok=true;
    for(int M : {1,2,3,17,64,65}) for(int K : {1024,4096,16384})
    for(unsigned seed : {1u,1234u,8675309u}) for(int cancellation : {0,1}) {
        std::mt19937 rng(seed);
        std::vector<float> A(size_t(M)*K),B(size_t(K)*5);
        for(float &v:A) v=sample(rng);
        for(float &v:B) v=sample(rng);
        if(cancellation) {
            // Adjacent products nearly cancel, but sit on different lanes.
            for(int m=0;m<M;++m) for(int k=0;k<K;k+=2) A[size_t(m)*K+k+1]=A[size_t(m)*K+k];
            for(int k=0;k<K;k+=2) for(int n=0;n<5;++n)
                B[size_t(k+1)*5+n]=-B[size_t(k)*5+n]+sample(rng)*0x1p-12f;
        }
        std::vector<double> ref(size_t(M)*5),sumabs(size_t(M)*5);
        for(int m=0;m<M;++m) for(int n=0;n<5;++n) for(int k=0;k<K;++k) {
            double product=double(A[size_t(m)*K+k])*double(B[size_t(k)*5+n]);
            ref[size_t(m)*5+n]+=product; sumabs[size_t(m)*5+n]+=std::abs(product);
        }
        const char *pattern=cancellation ? "cancellation" : "random";
        ok=run_config<4,2>("original",M,K,seed,pattern,A,B,ref,sumabs)&&ok;
        ok=run_config<4,4>("forced4",M,K,seed,pattern,A,B,ref,sumabs)&&ok;
        ok=run_config<2,2>("forced2",M,K,seed,pattern,A,B,ref,sumabs)&&ok;
    }
    if(!ok) throw std::runtime_error("CPU validation failed");
}
