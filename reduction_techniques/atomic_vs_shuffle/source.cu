#include <iostream>
#include "source.cuh"

#include <vector>

#define CUDA_CHECK(x) do { cudaError_t err=(x); if(err!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
  std::exit(1);} } while(0)

template <typename T> struct Sum { 
	__device__ __host__ T identity() const { return T(0); } 
  __device__ __host__ T operator()(T a, T b) const { return a + b; }
};

template <typename T> struct Max { 
	__device__ __host__ T identity() const { return std::numeric_limits<T>::lowest(); }
  __device__ __host__ T operator()(T a, T b) const { return a > b ? a : b; }
};

template <typename T> struct Min { 
	__device__ __host__ T identity() const { return std::numeric_limits<T>::max(); }
  __device__ __host__ T operator()(T a, T b) const { return a < b ? a : b; } 
};

// ---- Warp-level reduction using shuffle (no shared mem, no __syncthreads)
template <typename T, class Op>
__device__ T warp_reduce(T v, Op op) {
  unsigned mask = 0xffffffffu;
  // Tree reduce: 16,8,4,2,1
  for (int offset = 16; offset > 0; offset >>= 1) {
    T other = __shfl_down_sync(mask, v, offset);
    v = op(v, other);
  }
  return v;
}

template <typename T, class Op>
__global__ void reduce_atomic_global(const T* __restrict__ in, size_t n, T* out, Op op) {
  T local = op.identity();
  // grid-stride loop for full coverage without branchy tails
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    local = op(local, in[i]);

  // Atomics require the exact operation. For sum, atomicAdd exists; for min/max, use atomicCAS loop.
  // For generality, we’ll do per-block combine first via shared memory to shrink atomics:
  __shared__ T smem[256];              // assume blockDim.x <= 256
  smem[threadIdx.x] = local;
  __syncthreads();

  // tree in shared mem (stride halves). Branch is uniform across the block → minimal divergence.
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) smem[threadIdx.x] = op(smem[threadIdx.x], smem[threadIdx.x + stride]);
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    // One atomic per block. Implement minimal atomic helpers for generic ops:
    if constexpr (std::is_same<Op, Sum<T>>::value) {
      atomicAdd(out, smem[0]);
    } else if constexpr (std::is_same<Op, Max<T>>::value) {
      T old = *out, assumed;
      do {
        assumed = old;
        T cand = op(assumed, smem[0]); // max(assumed, block_val)
        old = atomicCAS((unsigned long long*)out,
                        *(unsigned long long*)&assumed,
                        *(unsigned long long*)&cand);
      } while (*(unsigned long long*)&old != *(unsigned long long*)&assumed);
    } else if constexpr (std::is_same<Op, Min<T>>::value) {
      T old = *out, assumed;
      do {
        assumed = old;
        T cand = op(assumed, smem[0]); // min(assumed, block_val)
        old = atomicCAS((unsigned long long*)out,
                        *(unsigned long long*)&assumed,
                        *(unsigned long long*)&cand);
      } while (*(unsigned long long*)&old != *(unsigned long long*)&assumed);
    }
  }
}


template <typename T, class Op>
__global__ void reduce_shuffle(const T* __restrict__ in, size_t n, T* __restrict__ out, Op op) {
  T thread_val = op.identity();

  // grid-stride to accumulate a chunk per thread
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x)
    thread_val = op(thread_val, in[i]);

  // Intra-warp reduction: no __syncthreads needed
  thread_val = warp_reduce(thread_val, op);

  // Each warp writes its result to shared memory
  static __shared__ T warp_partials[32];  // up to 1024 threads → 32 warps
  int lane = threadIdx.x & 31;
  int wid  = threadIdx.x >> 5;

  if (lane == 0) warp_partials[wid] = thread_val;
  __syncthreads(); // synchronize before the final warp reads

  // First warp reduces the per-warp values
  T block_val = op.identity();
  if (wid == 0) {
    block_val = (lane < (blockDim.x + 31) / 32) ? warp_partials[lane] : op.identity();
    block_val = warp_reduce(block_val, op);
    if (lane == 0) {
      // One atomic per block (see atomic handling in kernel above)
      if constexpr (std::is_same<Op, Sum<T>>::value) {
        atomicAdd(out, block_val);
      } else if constexpr (std::is_same<Op, Max<T>>::value) {
        T old = *out, assumed;
        do {
          assumed = old;
          T cand = op(assumed, block_val);
          old = atomicCAS((unsigned long long*)out,
                          *(unsigned long long*)&assumed,
                          *(unsigned long long*)&cand);
        } while (*(unsigned long long*)&old != *(unsigned long long*)&assumed);
      } else if constexpr (std::is_same<Op, Min<T>>::value) {
        T old = *out, assumed;
        do {
          assumed = old;
          T cand = op(assumed, block_val);
          old = atomicCAS((unsigned long long*)out,
                          *(unsigned long long*)&assumed,
                          *(unsigned long long*)&cand);
        } while (*(unsigned long long*)&old != *(unsigned long long*)&assumed);
      }
    }
  }
}


void callAdd() {
	using T = float;
  size_t N = 1<<24; // ~16.7M
  size_t bytes = N * sizeof(T);

  T *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(T)));

  // init on host
  std::vector<T> h(N);
  for (size_t i=0;i<N;++i) h[i] = T(1); // easy correctness: sum=N, max=1, min=1
  CUDA_CHECK(cudaMemcpy(d_in, h.data(), bytes, cudaMemcpyHostToDevice));

  dim3 block(256);
  dim3 grid((int)std::min<size_t>((N + block.x - 1)/block.x, 65535));

  // ---- Sum
  {
    T init = Sum<T>().identity();
    CUDA_CHECK(cudaMemcpy(d_out, &init, sizeof(T), cudaMemcpyHostToDevice));
    reduce_shuffle<T, Sum<T>><<<grid, block>>>(d_in, N, d_out, Sum<T>());
    CUDA_CHECK(cudaDeviceSynchronize());
    T got;
    CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(T), cudaMemcpyDeviceToHost));
    printf("Sum: expected=%zu got=%.0f\n", N, double(got));
  }

  // ---- Max
  {
    T init = Max<T>().identity();
    CUDA_CHECK(cudaMemcpy(d_out, &init, sizeof(T), cudaMemcpyHostToDevice));
    reduce_shuffle<T, Max<T>><<<grid, block>>>(d_in, N, d_out, Max<T>());
    CUDA_CHECK(cudaDeviceSynchronize());
    T got;
    CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(T), cudaMemcpyDeviceToHost));
    printf("Max: expected=1 got=%g\n", double(got));
  }

  // ---- Min
  {
    T init = Min<T>().identity();
    CUDA_CHECK(cudaMemcpy(d_out, &init, sizeof(T), cudaMemcpyHostToDevice));
    reduce_shuffle<T, Min<T>><<<grid, block>>>(d_in, N, d_out, Min<T>());
    CUDA_CHECK(cudaDeviceSynchronize());
    T got;
    CUDA_CHECK(cudaMemcpy(&got, d_out, sizeof(T), cudaMemcpyDeviceToHost));
    printf("Min: expected=1 got=%g\n", double(got));
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

}
