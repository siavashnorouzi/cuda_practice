// Standalone comparison executable; source.cu and its baseline harness stay unchanged.
// Including it keeps the original launch/test code and helpers directly available.
#include "source.cu"

template<int N, int NWarps = get_nwarps<N>()>
__global__ void matmul_mmvq_lane_merge(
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
    __shared__ float shmem[nwarps - 1][N][rows_per_cuda_block][WARP_SIZE];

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

    // Match mul_mat_vec_q(): merge corresponding lanes BEFORE shuffling.
    if (warp > 0) {
        for (int n = 0; n < N; ++n) {
            for (int r = 0; r < rows_per_cuda_block; ++r) {
                shmem[warp - 1][n][r][lane] = tmp[n][r];
            }
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
    for (int n = 0; n < N; ++n) {
        for (int r = 0; r < rows_per_cuda_block; ++r) {
            for (int w = 1; w < nwarps; ++w) {
                tmp[n][r] += shmem[w - 1][n][r][lane];
            }
            // Existing XOR helper uses offsets 16,8,4,2,1, as upstream.
            tmp[n][r] = warp_reduce_sum(tmp[n][r]);
            if (lane == r && row0 + r < M) {
                C[(row0 + r) * N + n] = tmp[n][r];
            }
        }
    }
}

template<int N, int NWarps = get_nwarps<N>()>
void launch_lane_merge(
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

    matmul_mmvq_lane_merge<N, NWarps>
        <<<grid, block, 0, stream>>>(A, B, C, M, K);
}

// Identical baseline test harness, with only launcher/function/config names changed.
template<int SerialWarps, int BatchWarps>
static bool run_lane_merge_config(const char *name, int M, int K, unsigned seed,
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
        launch_lane_merge<1,SerialWarps>(da.p,packed.p+size_t(n)*K,ds.p+size_t(n)*M,M,K);
        CUDA_CHECK(cudaGetLastError());
    }
    launch_lane_merge<5,BatchWarps>(da.p,db.p,dc.p,M,K);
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

static void callLaneMerge() {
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
        ok=run_lane_merge_config<4,2>("lane_merge_original",M,K,seed,pattern,A,B,ref,sumabs)&&ok;
        ok=run_lane_merge_config<4,4>("lane_merge_forced4",M,K,seed,pattern,A,B,ref,sumabs)&&ok;
        ok=run_lane_merge_config<2,2>("lane_merge_forced2",M,K,seed,pattern,A,B,ref,sumabs)&&ok;
    }
    if(!ok) throw std::runtime_error("CPU validation failed");
}

int main() {
    std::cout << "VARIANT baseline\n";
    callMatMul();
    std::cout << "VARIANT lane_merge\n";
    callLaneMerge();
}
