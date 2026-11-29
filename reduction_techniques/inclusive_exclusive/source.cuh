#pragma once

#include <cuda_runtime.h>

__global__ void addVectors(float* a, float* b, float* c, size_t size);

void callAdd();