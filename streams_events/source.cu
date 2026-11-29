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
	const int bytes = N * sizeof(float);

	float *h, *d;
	cudaMallocHost(&h, N * sizeof(float));
	cudaMalloc(&d, N * sizeof(float));

	cudaStream_t sH2D, sCompute, sD2H;
	cudaStreamCreate(&sH2D);
	cudaStreamCreate(&sCompute);
	cudaStreamCreate(&sD2H);

	cudaEvent_t evtH2Ddone, evtComputeDone;
	cudaEventCreate(&evtH2Ddone);
	cudaEventCreate(&evtComputeDone);

	for (int i = 0; i < N; ++i) h[i] = float(i);

	cudaMemcpyAsync(d, h, bytes,
									cudaMemcpyHostToDevice, sH2D);

	cudaEventRecord(evtH2Ddone, sH2D);
	cudaStreamWaitEvent(sCompute, evtH2Ddone);
	kernel<<<(N + 255) / 256, 256, 0, sCompute>>>(d, N, 2.0f);
	
	cudaEventRecord(evtComputeDone, sCompute);
	cudaStreamWaitEvent(sD2H, evtComputeDone);

	cudaMemcpyAsync(h, d, bytes,
									cudaMemcpyDeviceToHost, sD2H);

	cudaStreamSynchronize(sD2H);
	
	std::cout << "Done!\n";

	cudaStreamDestroy(sH2D);
	cudaStreamDestroy(sCompute);
	cudaStreamDestroy(sD2H);

	cudaEventDestroy(evtComputeDone);
	cudaEventDestroy(evtH2Ddone);

	cudaFree(d);
	cudaFreeHost(h);
}