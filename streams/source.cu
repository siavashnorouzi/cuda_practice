#include <iostream>
#include "source.cuh"

#define CUDA_CHECK(call)       \
	do                           \
	{                            \
		cudaError_t err = call;    \
		if (err != cudaSuccess)    \
		{                          \
			std::cerr << "Error!\n"; \
			exit(1);                 \
		}                          \
	} while (0)

__global__ void kernel(float* data, int n, float alpha)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (idx < n) data[idx] *= alpha;
}

void callKernel()
{
	const int N = 1 << 20;
	const int chunk = N / 2;

	float *h, *d;
	cudaMallocHost(&h, N * sizeof(float));
	cudaMalloc(&d, N * sizeof(float));

	cudaStream_t s0, s1;
	cudaStreamCreate(&s0);
	cudaStreamCreate(&s1);

	for (int i = 0; i < N; ++i) h[i] = float(i);

	cudaMemcpyAsync(d, h, chunk * sizeof(float),
									cudaMemcpyHostToDevice, s0);
	kernel<<<(chunk + 255) / 256, 256, 0, s0>>>(d, chunk, 2.0f);
	cudaMemcpyAsync(h, d, chunk * sizeof(float),
									cudaMemcpyDeviceToHost, s0);

	cudaMemcpyAsync(d + chunk, h + chunk, chunk * sizeof(float),
									cudaMemcpyHostToDevice, s1);

	kernel<<<(chunk + 255) / 256, 256, 0, s1>>>(d + chunk, chunk, 2.0f);								
	cudaMemcpyAsync(h + chunk, d + chunk, chunk * sizeof(float),
									cudaMemcpyDeviceToHost, s1);

	cudaStreamSynchronize(s0);
	cudaStreamSynchronize(s1);
	
	std::cout << "Done!\n";

	cudaStreamDestroy(s0);
	cudaStreamDestroy(s1);

	cudaFree(d);
	cudaFreeHost(h);
}