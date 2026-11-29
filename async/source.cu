#include <cuda_runtime.h>
#include <cstdio>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>

#define CUDA_CHECK(call)                                               \
	do                                                                   \
	{                                                                    \
		cudaError_t err__ = (call);                                        \
		if (err__ != cudaSuccess)                                          \
		{                                                                  \
			std::cerr << "CUDA error " << cudaGetErrorString(err__)          \
								<< " at " << __FILE__ << ":" << __LINE__ << std::endl; \
			std::exit(1);                                                    \
		}                                                                  \
	} while (0)

__global__ void kernel(const float *__restrict__ in,
											 float *__restrict__ out,
											 int N)
{
	extern __shared__ float smem[];

	int tid = threadIdx.x;
	int gid = blockIdx.x * blockDim.x + tid;

	float *sptr = smem + tid * 4;
	const float *gptr = in + gid * 4;

	// Convert generic pointer → shared address (32-bit)
	unsigned int smem_addr =
			static_cast<unsigned int>(__cvta_generic_to_shared(sptr));

	asm volatile(
			"cp.async.ca.shared.global [%0], [%1], 16;\n"
			:
			: "r"(smem_addr), // 32-bit shared address
				"l"(gptr)				// 64-bit global address
	);

	// Commit async copies
	asm volatile("cp.async.commit_group;\n");

	// Wait until all async copies in the group complete
	asm volatile("cp.async.wait_group 0;\n");

	__syncthreads();

	// Consume shared memory
	if (gid * 4 + 3 < N)
	{
		for (int i = 0; i < 4; ++i)
		{
			out[gid * 4 + i] = smem[tid * 4 + i];
		}
	}
}

// ----------------------------------------------------------------------------
// Test harness
// ----------------------------------------------------------------------------
void callKernel()
{
	constexpr int N = 1024;
	float *d_in, *d_out;

	cudaMalloc(&d_in, N * sizeof(float));
	cudaMalloc(&d_out, N * sizeof(float));

	dim3 block(128);
	dim3 grid((N / 4 + block.x - 1) / block.x);

	size_t smemBytes = block.x * 4 * sizeof(float);

	kernel<<<grid, block, smemBytes>>>(d_in, d_out, N);

	cudaDeviceSynchronize();

	cudaFree(d_in);
	cudaFree(d_out);
}
