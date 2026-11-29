#include <iostream>
#include "source.cuh"

#define CUDA_CHECK(call) \
	do { \
		cudaError_t err = call; \
		if (err != cudaSuccess) { \
			std::cerr << "Error!\n"; \
			exit(1); \
		} \
	} while(0)

struct FooTruct {
	float* a;
	float* b;
};

void InitFoo(FooTruct** foo, size_t size, bool cuda) {
	if (cuda) {
		FooTruct h{};
		CUDA_CHECK(cudaMalloc(&h.a, size * sizeof(float)));
		CUDA_CHECK(cudaMalloc(&h.b, size * sizeof(float)));
		CUDA_CHECK(cudaMalloc(foo, sizeof(FooTruct)));
		// Copy the host struct (holding device pointers) into device memory
		CUDA_CHECK(cudaMemcpy(*foo, &h, sizeof(FooTruct), cudaMemcpyHostToDevice));
	} else {
		*foo = (FooTruct*)malloc(sizeof(FooTruct));
		(*foo)->a = (float*)malloc(size * sizeof(float));
		(*foo)->b = (float*)malloc(size * sizeof(float));
	}
}

void D2H(FooTruct* foo_gpu, FooTruct* foo_cpu, size_t size) {
	FooTruct tmp{};
	CUDA_CHECK(cudaMemcpy(&tmp, foo_gpu, sizeof(FooTruct), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(foo_cpu->a, tmp.a, size * sizeof(float), cudaMemcpyDeviceToHost));
	CUDA_CHECK(cudaMemcpy(foo_cpu->b, tmp.b, size * sizeof(float), cudaMemcpyDeviceToHost));
}

void pretty_print(FooTruct* foo, size_t size) {
	for (size_t i = 0; i < size; ++i) {
		std::cout << foo->a[i] << " ";
	}

	std::cout << "\n";

	for (size_t i = 0; i < size; ++i) {
		std::cout << foo->b[i] << " ";
	}
}

__global__ void kernel(FooTruct* fooTruct, size_t size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

	if (idx >= size) {
		printf("Oops!!!\n");
		return;
	}

	fooTruct->a[idx] = (float)idx;
	fooTruct->b[idx] = 2.0f * (float)idx;
}

void callKernel() {
	size_t array_size = 3200;
	
	FooTruct* foo_cpu = nullptr;
	FooTruct* foo_gpu = nullptr;

	std::cout << "Initing...\n";

	InitFoo(&foo_cpu, array_size, false);
	std::cout << "CPU Init done\n";
	InitFoo(&foo_gpu, array_size, true);
	std::cout << "GPU Init done\n";

	std::cout << "Init done\n";

	uint threads_per_block = 256;
  uint blocks_per_grid =
			(array_size + threads_per_block - 1) / threads_per_block;

	std::cout << "Calling kernel...\n";
	kernel<<<blocks_per_grid, threads_per_block>>>(foo_gpu, array_size);
	std::cout << "Kernel done\n";

	CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

	std::cout << "Calling D2H\n";
	D2H(foo_gpu, foo_cpu, array_size);
	std::cout << "D2H Done\n";

	pretty_print(foo_cpu, array_size);

	// free cpu
	free(foo_cpu->a);
	free(foo_cpu->b);
	free(foo_cpu);

	// free gpu
	FooTruct tmp{};
	CUDA_CHECK(cudaMemcpy(&tmp, foo_gpu, sizeof(FooTruct), cudaMemcpyDeviceToHost));

	cudaFree(tmp.a);
	cudaFree(tmp.b);
	cudaFree(foo_gpu);

}
