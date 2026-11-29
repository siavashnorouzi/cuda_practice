#include <stdio.h>
#include <limits.h>

bool checkResults(float *gold, float *d_data, int dimx, int dimy, float rel_tol) {
  for (int iy = 0; iy < dimy; ++iy) {
    for (int ix = 0; ix < dimx; ++ix) {
      int idx = iy * dimx + ix;

      float gdata = gold[idx];
      float ddata = d_data[idx];

      if (isnan(gdata) || isnan(ddata)) {
        printf("Nan detected: gold %f, device %f\n", gdata, ddata);
        return false;
      }

      float rdiff;
      if (fabs(gdata) == 0.f)
        rdiff = fabs(ddata);
      else
        rdiff = fabs(gdata - ddata) / fabs(gdata);

      if (rdiff > rel_tol) {
        printf("Error solutions don't match at iy=%d, ix=%d.\n", iy, ix);
        printf("gold: %f, device: %f\n", gdata, ddata);
        printf("rdiff: %f\n", rdiff);
        return false;
      }
    }
  }
  return true;
}

void computeCpuResults(float *g_data, int dimx, int dimy, int niterations,
                       int nreps) {
  for (int r = 0; r < nreps; r++) {
    printf("Rep: %d\n", r);
#pragma omp parallel for
    for (int iy = 0; iy < dimy; ++iy) {
      for (int ix = 0; ix < dimx; ++ix) {
        int idx = iy * dimx + ix;

        float value = g_data[idx];

        for (int i = 0; i < niterations; i++) {
          if (ix % 4 == 0) {
            value += sqrtf(logf(value) + 1.f);
          } else if (ix % 4 == 1) {
            value += sqrtf(cosf(value) + 1.f);
          } else if (ix % 4 == 2) {
            value += sqrtf(sinf(value) + 1.f);
          } else if (ix % 4 == 3) {
            value += sqrtf(tanf(value) + 1.f);
          }
        }
        g_data[idx] = value;
      }
    }
  }
}

// Version submitted to NVIDIA
__global__ void kernel_A(float *g_data, int dimx, int dimy, int niterations) {
  int group = blockDim.x * blockIdx.x + threadIdx.x;
  int row = blockDim.y * blockIdx.y + threadIdx.y;

  if (row >= dimy) return;

	int base_col = 4 * group;

	if (base_col + 3 >= dimx) return;

	int row_base = row * dimx;

  int col_idx_0 = row_base + base_col + 0;
  int col_idx_1 = row_base + base_col + 1;
  int col_idx_2 = row_base + base_col + 2;
  int col_idx_3 = row_base + base_col + 3;

	// Each thread processes 4 adjacent columns so that all four SFU operations
	// are executed unconditionally, eliminating warp divergence and masked execution
  float col_0 = g_data[col_idx_0];
  float col_1 = g_data[col_idx_1];
  float col_2 = g_data[col_idx_2];
  float col_3 = g_data[col_idx_3];

  #pragma unroll
  for (int i = 0; i < niterations; i++) {
    col_0 += sqrtf(logf(col_0) + 1.f);
    col_1 += sqrtf(cosf(col_1) + 1.f);
    col_2 += sqrtf(sinf(col_2) + 1.f);
    col_3 += sqrtf(tanf(col_3) + 1.f);
  }

  g_data[col_idx_0] = col_0;
  g_data[col_idx_1] = col_1;
  g_data[col_idx_2] = col_2;
  g_data[col_idx_3] = col_3;
}

__global__ void kernel_A_2(float *g_data, int dimx, int dimy, int niterations) {
  int group = blockDim.x * blockIdx.x + threadIdx.x;
  int row = blockDim.y * blockIdx.y + threadIdx.y;

  if (row >= dimy) return;

	int base_col = 4 * group;

	if (base_col + 3 >= dimx) return;

	int row_base = row * dimx;

  float4* g4 = reinterpret_cast<float4*>(g_data);

  int idx4 = (row_base + base_col) >> 2;

  float4 v4 = g4[idx4];

  float col_0 = v4.x;
  float col_1 = v4.y;
  float col_2 = v4.z;
  float col_3 = v4.w;

  #pragma unroll
  for (int i = 0; i < niterations; i++) {
    col_0 += sqrtf(logf(col_0) + 1.f);
    col_1 += sqrtf(cosf(col_1) + 1.f);
    col_2 += sqrtf(sinf(col_2) + 1.f);
    col_3 += sqrtf(tanf(col_3) + 1.f);
  }

  g4[idx4] = make_float4(col_0, col_1, col_2, col_3);
}


void launchKernel(float * d_data, int dimx, int dimy, int niterations) {
  // Only change the contents of this function and the kernel(s). You may
  // change the kernel's function signature as you see fit. 

  //query number of SMs
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  //int num_sms = prop.multiProcessorCount;

	const size_t num_of_groups = (dimx + 3) / 4;

  const dim3 block(32, 32);
	dim3 grid;
	grid.x = (num_of_groups + block.x - 1) / block.x;
	grid.y = (dimy + block.y - 1) / block.y;
  //kernel_A<<<grid, block>>>(d_data, dimx, dimy, niterations);
  kernel_A_2<<<grid, block>>>(d_data, dimx, dimy, niterations);
}

float timing_experiment(float *d_data,
                        int dimx, int dimy, int niterations, int nreps) {
  float elapsed_time_ms = 0.0f;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start, 0);
  for (int i = 0; i < nreps; i++) {
    launchKernel(d_data, dimx, dimy, niterations);
  }
  cudaEventRecord(stop, 0);
  cudaDeviceSynchronize();
  cudaEventElapsedTime(&elapsed_time_ms, start, stop);
  elapsed_time_ms /= nreps;

  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  return elapsed_time_ms;
}

int main() {
  int dimx = 8 * 1024;
  int dimy = 8 * 1024;

  int nreps = 10;
  int niterations = 5;

  int nbytes = dimx * dimy * sizeof(float);

  float *d_data = 0, *h_data = 0, *h_gold = 0;
  cudaMalloc((void **)&d_data, nbytes);
  if (0 == d_data) {
    printf("couldn't allocate GPU memory\n");
    return -1;
  }
  printf("allocated %.2f MB on GPU\n", nbytes / (1024.f * 1024.f));
  h_data = (float *)malloc(nbytes);
  h_gold = (float *)malloc(nbytes);
  if (0 == h_data || 0 == h_gold) {
    printf("couldn't allocate CPU memory\n");
    return -2;
  }
  printf("allocated %.2f MB on CPU\n", 2.0f * nbytes / (1024.f * 1024.f));
  for (int i = 0; i < dimx * dimy; i++) h_gold[i] = 1.0f + 0.01*(float)rand()/(float)RAND_MAX;
  cudaMemcpy(d_data, h_gold, nbytes, cudaMemcpyHostToDevice);

  timing_experiment(d_data, dimx, dimy, niterations, 1);
  printf("Verifying solution\n");

  cudaMemcpy(h_data, d_data, nbytes, cudaMemcpyDeviceToHost);

  float rel_tol = .001;
  computeCpuResults(h_gold, dimx, dimy, niterations, 1);
  bool pass = checkResults(h_gold, h_data, dimx, dimy, rel_tol);

  if (pass) {
    printf("Results are correct\n");
  } else {
    printf("FAIL:  results are incorrect\n");
  }  

  float elapsed_time_ms = 0.0f;
 
  elapsed_time_ms = timing_experiment(d_data, dimx, dimy, niterations,
                                      nreps);
  printf("A:  %8.2f ms\n", elapsed_time_ms);

  printf("CUDA: %s\n", cudaGetErrorString(cudaGetLastError()));

  if (d_data) cudaFree(d_data);
  if (h_data) free(h_data);

  cudaDeviceReset();

  return 0;
}

