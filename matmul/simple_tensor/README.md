# Your first Tensor Core matrix multiplication

This example computes `C = A * B` for A[32,16] and B[16,48], producing C[32,48] using CUDA's
WMMA (warp matrix multiply accumulate) API. Start with `source.cu`; it contains
both the GPU kernel and a CPU calculation to check the answer.

## Build and run

From the repository root:

```bash
cmake -S cuda/simple_tensor -B cuda/simple_tensor/build
cmake --build cuda/simple_tensor/build
./cuda/simple_tensor/build/simple_tensor
```

You need the CUDA toolkit, CMake 3.24+, and a supported NVIDIA GPU with Tensor
Cores. CMake targets your installed GPU by default. This example was built and
run on the RTX 5090; all 1536 results matched the CPU with zero error.

## What is a tensor?

A tensor is an array with a shape. A single number is a rank-0 tensor; a vector
is rank 1; a matrix is rank 2. This example uses rank-2 tensors of shapes `[32,16]`, `[16,48]`, and `[32,48]`.
A **Tensor Core** is GPU hardware that accelerates small matrix operations.
You can work with tensors without using Tensor Cores, too.

Matrices here are contiguous and row-major. Element `(row, col)` lives at
`data[row * width + col]` (width is K for A and N for B/C). Matrix multiplication combines a row of A with a column
of B:

```text
C[row,col] = sum over k of A[row,k] * B[k,col]
```

This is different from elementwise multiplication, which would simply compute
`C[row,col] = A[row,col] * B[row,col]`.

## Read the kernel in five steps

1. Declare fragments for A, B, and C. Each fragment holds part of a matrix tile
   across the registers of all 32 threads in a warp.
2. Initialize the accumulator C to zero with `fill_fragment`.
3. Load A and B from GPU memory using `load_matrix_sync`.
4. Call `mma_sync` to compute `C = A * B + C` using Tensor Cores.
5. Store C back to GPU memory using `store_matrix_sync`.

The host code allocates GPU memory, copies inputs, launches **six blocks with
32 threads each** (one warp per 16 x 16 output tile), copies the result back, and compares it with the CPU calculation.
All 32 threads must execute these WMMA operations together. A fragment's
internal mapping to lanes is opaque; it is not one output per thread.

A and B use `half` (FP16), while C accumulates in `float` (FP32). The initial
small integer inputs are exactly representable. Arbitrary fractional inputs
can lose precision when converted to FP16; float accumulation does not restore
that lost input precision.

## Try these next

- Fill A with ones and B with twos. Every result should be 32 because K is 16.
- Change M and N to other positive multiples of 16. The grid is derived from
  these dimensions, and the CPU reference checks every output.
- Change `fill_fragment(c_tile, 0.0f)` to `1.0f` and start each CPU reference
  output at 1. This demonstrates the accumulation term in `A * B + C`.

Keep K at 16 for this kernel. The fragment dimensions remain 16 x 16 x 16;
M and N describe the full matrices, not the fragment shape. Larger K requires
an accumulation loop over input tiles. Dimensions not divisible by 16 require
edge handling, such as zero padding. A static assertion prevents unsupported
dimensions in this example.
This is a learning example, not a performance benchmark or a general matmul library.
