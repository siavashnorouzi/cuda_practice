#include <iostream>
#include "source.cuh"

#include <vector>

#define CUDA_CHECK(x) do { cudaError_t err=(x); if(err!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
  std::exit(1);} } while(0)

//-------------------------------------------------------------
// Kernel: Exclusive prefix sum (Blelloch scan, single block)
//-------------------------------------------------------------
__global__ void scanExclusiveBlelloch(const int* d_in, int* d_out, int n) {
  extern __shared__ int temp[]; // shared memory array
  int thid = threadIdx.x;
  int offset = 1;

  // ---- Load input into shared memory ----
  // Each thread loads one element
  temp[2 * thid]     = d_in[2 * thid];
  temp[2 * thid + 1] = d_in[2 * thid + 1];

  // ==============================================================
  // 1️⃣ UPSWEEP PHASE (build partial sums)
  // ==============================================================
  for (int d = n >> 1; d > 0; d >>= 1) {
    __syncthreads();
    if (thid < d) {
      int ai = offset * (2 * thid + 1) - 1;
      int bi = offset * (2 * thid + 2) - 1;
      temp[bi] += temp[ai];
      printf("Upsweep: d = %d,\t thid = %d,\t offset = %d,\t ai = %d,\t bi = %d\n", d, thid, offset, ai, bi);
    }
    offset *= 2;
  }

  // Clear the last element to make it exclusive
  if (thid == 0) temp[n - 1] = 0;

  // ==============================================================
  // 2️⃣ DOWNSWEEP PHASE (propagate prefix sums)
  // ==============================================================
  for (int d = 1; d < n; d *= 2) {
    offset >>= 1;
    __syncthreads();
    if (thid < d) {
      int ai = offset * (2 * thid + 1) - 1;
      int bi = offset * (2 * thid + 2) - 1;

      int t = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] += t;
      printf("Downsweep: d = %d,\t thid = %d,\t offset = %d,\t ai = %d,\t bi = %d\n", d, thid, offset, ai, bi);
    }
  }
  __syncthreads();

  // ---- Write results to output ----
  d_out[2 * thid]     = temp[2 * thid];
  d_out[2 * thid + 1] = temp[2 * thid + 1];
}


void callAdd() {
	const int N = 8;
  int h_in[N]  = {3, 1, 7, 0, 4, 1, 6, 3};
  int h_out[N] = {0};

  int *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in,  N * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in, N * sizeof(int), cudaMemcpyHostToDevice));

  int threads = N / 2;           // half because each thread loads 2 elements
  //int threads = N;
  int sharedBytes = N * sizeof(int);

  scanExclusiveBlelloch<<<1, threads, sharedBytes>>>(d_in, d_out, N);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(int), cudaMemcpyDeviceToHost));

  std::cout << "Input : ";
  for (int i = 0; i < N; i++) std::cout << h_in[i] << " ";
  std::cout << "\nOutput: ";
  for (int i = 0; i < N; i++) std::cout << h_out[i] << " ";
  std::cout << "\n";

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));

}
