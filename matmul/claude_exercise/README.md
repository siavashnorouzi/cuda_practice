# Project 0 — M0 harness

Kernel-agnostic FP16 tensor-core GEMM benchmark. Produces the one number that
the whole project is a claim about: **% of cuBLAS throughput on sm_120**.

Every milestone kernel (M1 SIMT → M2 WMMA → M3 mma.sync+cp.async+swizzle →
M5 CuTe) drops in behind a single signature and is measured on identical
ground.

## Layout

```
gemm_harness.h      conventions, kernel signature, registry, problem set
harness.cu          cuBLASLt reference, event timing, verification, driver
kernels/
  naive_simt.cu     placeholder candidate (your M1 starting point)
CMakeLists.txt
```

## Build

Requires CUDA Toolkit >= 12.8 (sm_120 support).

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

```bash
./build/bench                       # full sweep, all registered kernels
./build/bench --tag sq4096          # one problem shape
./build/bench --kernel naive        # one kernel
./build/bench --iters 200 --tol 1e-2
```

Output per shape:

```
[sq4096     ]  4096 x  4096 x  4096
  cuBLASLt         1.234 ms    111.30 TFLOP/s   (reference)
  naive_simt      98.765 ms      1.39 TFLOP/s      1.3% of cuBLAS   [PASS rel_fro=4.88e-04]
```

## Lock clocks before trusting any number

Boost clocks drift under thermal/power, which is the #1 source of phantom
regressions. Pin them:

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc <min>,<max>   # query supported with: nvidia-smi -q -d SUPPORTED_CLOCKS
# ... run benchmarks ...
sudo nvidia-smi -rgc                # reset when done
```

## Conventions (do not deviate)

- All matrices **row-major**, FP16 storage, **FP32 accumulation**.
- `A: M×K`, `B: K×N`, `C: M×N`; computes `C = alpha·(A@B) + beta·C`.
- Kernel launch wrappers are **async** — enqueue on the stream and return; the
  harness owns all sync and timing.
- The cuBLASLt reference handles the row-major↔column-major swap internally, so
  your kernels only ever see clean row-major `M,N,K`.

## Adding a kernel (M1 onward)

1. New file under `kernels/`, implement the `GemmLaunch` signature.
2. Self-register at file scope:
   `static const bool _reg = register_kernel({"my_kernel", launch});`
3. Add the file to `CMakeLists.txt`.

It then appears automatically in the table, verified and timed against cuBLAS.

## Notes / things to validate on hardware

This was written without a GPU to compile against — sanity-check on the 5090:

- **cuBLASLt heuristic**: if `cublasLtMatmulAlgoGetHeuristic` returns 0 for a
  shape, bump the workspace (`workspace_size`) or relax the preference. The
  swap mapping (m=N, n=M, k=K) is the part most worth eyeballing first.
- **Registration across TUs**: kept because object files are linked directly
  into the executable. If you later move kernels into a static lib, you'll need
  `--whole-archive` (or an explicit anchor) so the static initializers survive.
- **Tolerance**: `2e-2` relative-Frobenius is a starting gate for FP16 output.
  Tighten once you've seen real numbers.
