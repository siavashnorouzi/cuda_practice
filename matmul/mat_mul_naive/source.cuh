#pragma once

#include <cuda_runtime.h>

__global__ void MatMulKernel(float* A, float* B, float* C, int M, int N, int P);

void callMatMul();