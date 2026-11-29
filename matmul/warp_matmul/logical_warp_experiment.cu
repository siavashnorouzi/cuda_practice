// Include the unchanged prior experiment; give its standalone entry point a new name.
#define main previous_reduction_experiment_main
#include "reduction_order_experiment.cu"
#undef main
#include <array>
#include <string>

// Two physical warps execute the four native logical-warp accumulation chains.
// tmp[0] belongs to logical tid; tmp[1] belongs to logical tid + 64.
template<int N>
__global__ void matmul_mmvq_logical4(const float *__restrict__ A,
                                    const float *__restrict__ B,
                                    float *__restrict__ C, int M, int K) {
    constexpr int rows_per_cuda_block = get_rows_per_block<N>();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = WARP_SIZE * warp + lane;
    const int row0 = rows_per_cuda_block * blockIdx.x;
    float tmp[2][N][rows_per_cuda_block] = {};
    __shared__ float shmem[3][N][rows_per_cuda_block][WARP_SIZE];

    // Each chain starts at its native logical tid and advances by 128.
    // The chains stay independent until the native four-warp merge stage.
    for (int logical = 0; logical < 2; ++logical) {
        for (int k = tid + 64 * logical; k < K; k += 128) {
            for (int m = row0; m < row0 + rows_per_cuda_block; ++m) {
                if (m < M) {
                    for (int n = 0; n < N; ++n) {
                        tmp[logical][n][m - row0] += A[m * K + k] * B[k * N + n];
                    }
                }
            }
        }
    }
    // Physical warp 1 writes logical warp 1. Both physical warps write
    // their second accumulator, belonging to logical warps 2 and 3.
    for (int n = 0; n < N; ++n) {
        for (int r = 0; r < rows_per_cuda_block; ++r) {
            if (warp > 0) shmem[0][n][r][lane] = tmp[0][n][r];
            shmem[warp + 1][n][r][lane] = tmp[1][n][r];
        }
    }
    __syncthreads();
    if (warp > 0) return;
    for (int n = 0; n < N; ++n) {
        for (int r = 0; r < rows_per_cuda_block; ++r) {
            // Exactly ((logical0 + logical1) + logical2) + logical3.
            for (int w = 1; w < 4; ++w) {
                tmp[0][n][r] += shmem[w - 1][n][r][lane];
            }
            tmp[0][n][r] = warp_reduce_sum(tmp[0][n][r]);
            if (lane == r && row0 + r < M) C[(row0 + r) * N + n] = tmp[0][n][r];
        }
    }
}

enum Config { Native4, Native2, Logical4 };
static const char *config_name(int c) {
    return c == Native4 ? "native4" : c == Native2 ? "native2" : "physical2_logical4";
}
static void launch_config(int c, const float *A, const float *B, float *C, int M, int K, cudaStream_t stream = 0) {
    if (c == Native4) launch_lane_merge<5,4>(A,B,C,M,K,stream);
    else if (c == Native2) launch_lane_merge<5,2>(A,B,C,M,K,stream);
    else matmul_mmvq_logical4<5><<<dim3((M+1)/2),dim3(32,2),0,stream>>>(A,B,C,M,K);
    CUDA_CHECK(cudaGetLastError());
}
struct Inputs {
    int M, K;
    unsigned seed;
    bool cancellation;
    std::vector<float> A, B;
    std::vector<double> ref, sumabs;
    Inputs(int m, int k, unsigned s, bool cancel) : M(m),K(k),seed(s),cancellation(cancel),
        A(size_t(M)*K), B(size_t(K)*5), ref(size_t(M)*5), sumabs(size_t(M)*5) {
        // Identical input generation to both preserved experiments.
        std::mt19937 rng(seed);
        for(float &v:A) v=sample(rng);
        for(float &v:B) v=sample(rng);
        if(cancellation) {
            for(int m=0;m<M;++m) for(int k=0;k<K;k+=2) A[size_t(m)*K+k+1]=A[size_t(m)*K+k];
            for(int k=0;k<K;k+=2) for(int n=0;n<5;++n)
                B[size_t(k+1)*5+n]=-B[size_t(k)*5+n]+sample(rng)*0x1p-12f;
        }
        for(int m=0;m<M;++m) for(int n=0;n<5;++n) for(int k=0;k<K;++k) {
            double product=double(A[size_t(m)*K+k])*double(B[size_t(k)*5+n]);
            ref[size_t(m)*5+n]+=product; sumabs[size_t(m)*5+n]+=std::abs(product);
        }
    }
    const char *pattern() const {return cancellation ? "cancellation" : "random";}
};
struct Trial {
    DeviceBuffer A,B,packed,serial;
    std::array<std::vector<float>,3> output;
    std::vector<float> serial_host;
    // Device allocations are reused for validation/measurement of a given case.
    DeviceBuffer c0,c1,c2;
    Trial(const Inputs &x) : A(x.A.size()), B(x.B.size()), packed(x.B.size()),
        serial(size_t(x.M)*5), serial_host(size_t(x.M)*5),
        c0(size_t(x.M)*5),c1(size_t(x.M)*5),c2(size_t(x.M)*5) {
        CUDA_CHECK(cudaMemcpy(A.p,x.A.data(),x.A.size()*sizeof(float),cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(B.p,x.B.data(),x.B.size()*sizeof(float),cudaMemcpyHostToDevice));
        std::vector<float> columns(x.B.size()),raw(serial_host.size());
        for(int n=0;n<5;++n) for(int k=0;k<x.K;++k) columns[size_t(n)*x.K+k]=x.B[size_t(k)*5+n];
        CUDA_CHECK(cudaMemcpy(packed.p,columns.data(),columns.size()*sizeof(float),cudaMemcpyHostToDevice));
        for(int n=0;n<5;++n) {
            launch_lane_merge<1,4>(A.p,packed.p+size_t(n)*x.K,serial.p+size_t(n)*x.M,x.M,x.K);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(raw.data(),serial.p,raw.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(int m=0;m<x.M;++m) for(int n=0;n<5;++n) serial_host[size_t(m)*5+n]=raw[size_t(n)*x.M+m];
        for(int c=0;c<3;++c) {
            output[c].resize(serial_host.size());
            launch_config(c,A.p,B.p,device_output(c),x.M,x.K);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for(int c=0;c<3;++c) CUDA_CHECK(cudaMemcpy(output[c].data(),device_output(c),output[c].size()*sizeof(float),cudaMemcpyDeviceToHost));
    }
    float *device_output(int c) {return c==0 ? c0.p : c==1 ? c1.p : c2.p;}
};
struct Difference {
    size_t count=0;
    double maxabs=0;
    uint64_t maxulp=0;
};
static Difference compare(const std::vector<float> &a, const std::vector<float> &b) {
    Difference d;
    for(size_t i=0;i<a.size();++i) {
        d.count+=bits(a[i])!=bits(b[i]);
        d.maxabs=std::max(d.maxabs,std::abs(double(a[i])-double(b[i])));
        if(std::isfinite(a[i]) && std::isfinite(b[i])) d.maxulp=std::max(d.maxulp,ulps(a[i],b[i]));
    }
    return d;
}
static std::pair<size_t,double> cpu_check(const Inputs &x,const std::vector<float> &v) {
    size_t bad=0;double maxabs=0;
    for(size_t i=0;i<v.size();++i) {
        double e=std::abs(double(v[i])-x.ref[i]);
        maxabs=std::max(maxabs,e);
        bad+=!std::isfinite(v[i]) || e>1e-6+2e-6*x.sumabs[i];
    }
    return {bad,maxabs};
}
static bool validate(const Inputs &x, Trial &t) {
    auto cpu_serial=cpu_check(x,t.serial_host);
    bool ok=cpu_serial.first==0;
    for(int c=0;c<3;++c) {
        auto serial=compare(t.serial_host,t.output[c]);
        auto native=compare(t.output[0],t.output[c]);
        auto cpu=cpu_check(x,t.output[c]);
        std::cout << "CHECK," << config_name(c) << ',' << x.M << ',' << x.K << ',' << x.seed << ',' << x.pattern()
                  << ',' << t.serial_host.size() << ',' << serial.count << ',' << serial.maxabs << ',' << serial.maxulp
                  << ',' << native.count << ',' << native.maxabs << ',' << native.maxulp
                  << ',' << cpu.first << ',' << cpu.second << ',' << cpu_serial.first << ',' << cpu_serial.second << '\n';
        ok=ok && cpu.first==0 && (c==Native2 || (serial.count==0 && native.count==0));
        if(c==Logical4 && native.count) {
            int shown=0;
            for(size_t i=0;i<t.output[c].size() && shown<10;++i) if(bits(t.output[c][i])!=bits(t.output[0][i])) {
                std::cout << "MISMATCH (" << i/5 << ',' << i%5 << ") native=" << t.output[0][i]
                          << " logical=" << t.output[c][i] << " bits=" << std::hex << bits(t.output[0][i])
                          << '/' << bits(t.output[c][i]) << std::dec << '\n';++shown;
            }
        }
    }
    return ok;
}
static void resources() {
    for(int c=0;c<3;++c) {
        cudaFuncAttributes a{};
        if(c==Native4) CUDA_CHECK(cudaFuncGetAttributes(&a,matmul_mmvq_lane_merge<5,4>));
        else if(c==Native2) CUDA_CHECK(cudaFuncGetAttributes(&a,matmul_mmvq_lane_merge<5,2>));
        else CUDA_CHECK(cudaFuncGetAttributes(&a,matmul_mmvq_logical4<5>));
        std::cout << "RESOURCE," << config_name(c) << ',' << a.numRegs << ',' << a.localSizeBytes << ',' << a.sharedSizeBytes << '\n';
    }
}
// Time an already-instantiated chain of kernel nodes to avoid host launch gaps.
// Each sample is CUDA-event elapsed time for 100 nodes divided by 100.
static void benchmark(const Inputs &x,Trial &t) {
    constexpr int repeats=100, rounds=31, warmup=50;
    cudaGraph_t graphs[3]{};cudaGraphExec_t execs[3]{};
    cudaStream_t stream;CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t start,stop;CUDA_CHECK(cudaEventCreate(&start));CUDA_CHECK(cudaEventCreate(&stop));
    for(int c=0;c<3;++c) {
        for(int w=0;w<warmup;++w) launch_config(c,t.A.p,t.B.p,t.device_output(c),x.M,x.K,stream);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        for(int i=0;i<repeats;++i) launch_config(c,t.A.p,t.B.p,t.device_output(c),x.M,x.K,stream);
        CUDA_CHECK(cudaStreamEndCapture(stream,&graphs[c]));
        CUDA_CHECK(cudaGraphInstantiate(&execs[c],graphs[c],nullptr,nullptr,0));
        for(int w=0;w<5;++w) CUDA_CHECK(cudaGraphLaunch(execs[c],stream));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::array<std::vector<double>,3> times;
    for(int r=0;r<rounds;++r) for(int offset=0;offset<3;++offset) {
        int c=(r+offset)%3;
        CUDA_CHECK(cudaEventRecord(start,stream));CUDA_CHECK(cudaGraphLaunch(execs[c],stream));
        CUDA_CHECK(cudaEventRecord(stop,stream));CUDA_CHECK(cudaEventSynchronize(stop));
        float ms;CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
        double us=ms*1000.0/repeats;times[c].push_back(us);
        std::cout << "TIMING," << config_name(c) << ',' << x.M << ',' << x.K << ',' << x.seed << ',' << x.pattern()
                  << ',' << r << ',' << us << '\n';
    }
    for(int c=0;c<3;++c) {
        std::sort(times[c].begin(),times[c].end());
        std::cout << "BENCH," << config_name(c) << ',' << x.M << ',' << x.K << ',' << x.seed << ',' << x.pattern()
                  << ',' << times[c][rounds/2] << ',' << times[c].front() << ',' << times[c].back() << '\n';
        CUDA_CHECK(cudaGraphExecDestroy(execs[c]));CUDA_CHECK(cudaGraphDestroy(graphs[c]));
    }
    CUDA_CHECK(cudaEventDestroy(start));CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
}
int main(int argc,char **argv) {
    bool bench=argc==2 && std::string(argv[1])=="--benchmark";
    if(argc>1 && !bench && !(argc==2 && std::string(argv[1])=="--validate")) {
        std::cerr << "Usage: logical_warp_test [--validate|--benchmark]\n";return 2;
    }
    std::cout << std::setprecision(12);
    cudaDeviceProp p{};CUDA_CHECK(cudaGetDeviceProperties(&p,0));
    std::cout << "GPU," << p.name << ",SM," << p.major << p.minor << '\n';resources();
    std::cout << "CHECK,config,M,K,seed,pattern,elements,serial_mismatches,serial_max_abs,serial_max_ulp,native4_mismatches,native4_max_abs,native4_max_ulp,cpu_failures,cpu_max_abs,cpu_serial_failures,cpu_serial_max_abs\n";
    std::cout << "BENCH,config,M,K,seed,pattern,median_us,min_us,max_us\n";
    bool ok=true;
    // Complete the entire correctness suite BEFORE allowing any timing.
    for(int M : {1,2,3,17,64,65}) for(int K : {1024,4096,16384})
    for(unsigned seed : {1u,1234u,8675309u}) for(int cancel : {0,1}) {
        Inputs x(M,K,seed,cancel);Trial t(x);ok=validate(x,t)&&ok;
    }
    if(!ok) {std::cerr << "Validation/invariance failed; no benchmarks run.\n";return 1;}
    std::cout << "VALIDATION PASSED\n";
    if(bench) {
        std::cout << "TIMING,config,M,K,seed,pattern,round,us\n";
        for(int M : {1,2,3,17,64,65}) for(int K : {1024,4096,16384})
        for(unsigned seed : {1u,1234u,8675309u}) for(int cancel : {0,1}) {
            Inputs x(M,K,seed,cancel);Trial t(x);benchmark(x,t);
        }
    }
}
