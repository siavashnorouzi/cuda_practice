#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CHECK_CUDA(call)                                                   \
  do {                                                                     \
    cudaError_t err__ = (call);                                            \
    if (err__ != cudaSuccess) {                                            \
      std::cerr << "CUDA error: " << cudaGetErrorString(err__)             \
                << " at " << __FILE__ << ":" << __LINE__ << std::endl;     \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

__global__ void add_small(float* data, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
      data[idx] += 0.1f;
    }
}

__global__ void scale_small(float* data, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    data[idx] *= 0.99f;
  }
}

__global__ void tail_kernel(cudaGraphExec_t graph_exec) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    cudaGraphLaunch(graph_exec, cudaStreamGraphTailLaunch);
  }
}

void run_without_graph(float* d_data, int n, int iters, cudaStream_t stream) {
  int block = 256;
  int grid = (n + block - 1) / block;

  for (int i = 0; i < iters; ++i) {
    add_small<<<grid, block, 0, stream>>>(d_data, n);
    scale_small<<<grid, block, 0, stream>>>(d_data, n);
  }

  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

void run_with_graph(float* data, int n, int iters, cudaStream_t stream) {
  int block = 256;
  int grid = (n + block - 1) / block;

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  // Begin capture
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  add_small<<<grid, block, 0, stream>>>(data, n);
  scale_small<<<grid, block, 0, stream>>>(data, n);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));

  // Instantiate for host
  CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));

  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
  }

  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaGraphDestroy(graph));
  CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
}

// WRONG
void run_with_graph_tail_launch_0(float* data, int n, int iters, cudaStream_t stream) {
  int block = 256;
  int grid = (n + block - 1) / block;

  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  // Begin capture
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  add_small<<<grid, block, 0, stream>>>(data, n);
  scale_small<<<grid, block, 0, stream>>>(data, n);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
  
  // Instantiate for device
  CHECK_CUDA(cudaGraphInstantiateWithFlags(&graph_exec, graph, cudaGraphInstantiateFlagDeviceLaunch));
  // Upload before device launch
  CHECK_CUDA(cudaGraphUpload(graph_exec, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  for (int i = 0; i < iters; ++i) {
    tail_kernel<<<1, 1, 0, stream>>>(graph_exec);
  }

  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaGraphDestroy(graph));
  CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
}

void run_with_graph_tail_launch(float* data, int n, int iters, cudaStream_t stream) {
  const int block = 256;
  const int grid = (n + block - 1) / block;

  cudaGraph_t worker_graph = nullptr;
  cudaGraphExec_t worker_graph_exec = nullptr;

  cudaGraph_t launcher_graph = nullptr;
  cudaGraphExec_t launcher_graph_exec = nullptr;

  // Build the worker graph: add_small -> scale_small
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  add_small<<<grid, block, 0, stream>>>(data, n);
  CHECK_CUDA(cudaPeekAtLastError());
  scale_small<<<grid, block, 0, stream>>>(data, n);
  CHECK_CUDA(cudaPeekAtLastError());
  CHECK_CUDA(cudaStreamEndCapture(stream, &worker_graph));

  // Device-launchable graph
  CHECK_CUDA(cudaGraphInstantiateWithFlags(
      &worker_graph_exec,
      worker_graph,
      cudaGraphInstantiateFlagDeviceLaunch));

  // Upload before device launch
  CHECK_CUDA(cudaGraphUpload(worker_graph_exec, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // Build the launcher graph: one kernel node that tail-launches worker_graph_exec
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  tail_kernel<<<1, 1, 0, stream>>>(worker_graph_exec);
  CHECK_CUDA(cudaPeekAtLastError());
  CHECK_CUDA(cudaStreamEndCapture(stream, &launcher_graph));

  CHECK_CUDA(cudaGraphInstantiate(&launcher_graph_exec, launcher_graph, 0));

  // Host launches the launcher graph.
  // The kernel inside that graph tail-launches the worker graph.
  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(cudaGraphLaunch(launcher_graph_exec, stream));
  }

  CHECK_CUDA(cudaStreamSynchronize(stream));

  CHECK_CUDA(cudaGraphExecDestroy(launcher_graph_exec));
  CHECK_CUDA(cudaGraphDestroy(launcher_graph));
  CHECK_CUDA(cudaGraphExecDestroy(worker_graph_exec));
  CHECK_CUDA(cudaGraphDestroy(worker_graph));
}

int main() {
  constexpr int n = 1 << 20;
  constexpr int iters = 10000;

  std::vector<float> h_init(n, 1.0f);
  std::vector<float> h_out(n, 0.0f);

  float* d_data = nullptr;
  cudaStream_t stream;

  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDA(cudaMalloc(&d_data, sizeof(float) * n));

  // -----------------------------
  // Normal launches
  // -----------------------------
  CHECK_CUDA(cudaMemcpyAsync(
      d_data, h_init.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  run_without_graph(d_data, n, iters, stream);

  CHECK_CUDA(cudaMemcpy(
      h_out.data(), d_data, n * sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "Without graph, first element = " << h_out[0] << std::endl;

  // Reset input
  CHECK_CUDA(cudaMemcpyAsync(
      d_data, h_init.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  run_with_graph_tail_launch(d_data, n, iters, stream);

  CHECK_CUDA(cudaMemcpy(
      h_out.data(), d_data, n * sizeof(float), cudaMemcpyDeviceToHost));

  std::cout << "With graph, first element = " << h_out[0] << std::endl;

  CHECK_CUDA(cudaFree(d_data));
  CHECK_CUDA(cudaStreamDestroy(stream));
  return 0;
}