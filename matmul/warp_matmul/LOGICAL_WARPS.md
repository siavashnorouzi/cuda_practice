# Two physical warps emulating four logical warps

## Outcome

The experimental N=5 kernel is **bitwise identical to native four-warp llama-style N=5 and the N=1 four-warp serial reference for all 108 tested inputs**, comprising 13,680 outputs per configuration. Native two-warp N=5 still differs from that reference. CPU checks and Compute Sanitizer pass.

The physical/logical separation works numerically for these cases, but this unchanged-arithmetic, unoptimized implementation is slower than both native kernels on every tested shape by the aggregate median measure below. There is no demonstrated performance benefit.

## Implementation and preservation

`logical_warp_experiment.cu` includes the prior experiment with its main renamed, leaving both prior kernel implementations and their harnesses untouched. All old source, reports and result artifacts recorded in `logical_warp_preserved_sha256.json` retain their original SHA-256 checksums. The new report script verifies preservation and checks that the new native numerical metrics reproduce the prior llama-style experiment exactly.

The experimental block has `(32,2)` physical threads. Each thread owns two separate FP32 accumulator arrays, for logical IDs `tid` and `tid+64`. Both K loops advance by **128** and start from their corresponding logical IDs. The original `+= A[m*K+k]*B[k*N+n]` expression and per-logical-thread K sequence are preserved. The first and second logical chains are computed independently; they are not added together during accumulation.

Physical warp 1 stores logical warp 1 into shared slot 0. Physical warps 0 and 1 store their second accumulators (logical warps 2 and 3) into slots 1 and 2. Following a block barrier, physical warp 0 performs the same per-lane merge as native four-warp llama-style:

`((logical0 + logical1) + logical2) + logical3`

It then uses the existing XOR warp reduction, offsets 16,8,4,2,1, and lane r writes row r once. Logical warps remain separate until the exact native merge stage. Row blocking, boundary checks, output layout and FP32 arithmetic are preserved. No quantization, new reduction scheme, fast-math or kernel optimization was added.

## Correctness

Identical input generation to the existing experiments: M = 1,2,3,17,64,65; K = 1024,4096,16384; seeds 1,1234,8675309; mixed-sign random and paired cancellation patterns. Each case uses one common device A/B across all three batched launches. The serial reference uses five contiguous packed input columns and **native llama-style N=1 with four physical/logical warps**. The original reduce-each-warp-first baseline is preserved but is not the reference for this experiment.

| N=5 configuration | Compared outputs | Serial bit mismatches | Native 4/4 bit mismatches | Max absolute difference vs serial | Max ULP distance vs serial |
|---|---:|---:|---:|---:|---:|
| Native 4 physical / 4 logical | 13680 | 0 | 0 | 0 | 0 |
| Native 2 physical / 2 logical | 13680 | 11703 | 11703 | 5.53131103516e-05 | 1849688065 |
| Experimental 2 physical / 4 logical | 13680 | 0 | 0 | 0 | 0 |

Max absolute and ULP differences against native 4/4 are also zero for the experimental configuration. Native 2/2 has the same differences against native 4/4 as against serial, since native 4/4 matches serial exactly. The large ULP distance for native 2/2 includes near-zero cancellation cases; it is not a large absolute-error claim.

CPU validation uses double products/sums and the unchanged condition-aware tolerance `abs(gpu-ref) <= 1e-6 + 2e-6*sum(abs(double(A)*double(B)))`. Every output must be finite. All three N=5 configurations and the serial reference passed every case.

| Configuration | Max absolute CPU error | CPU failures |
|---|---:|---:|
| Native 4 physical / 4 logical | 3.57378322539e-05 | 0 |
| Native 2 physical / 2 logical | 5.64196281374e-05 | 0 |
| Experimental 2 physical / 4 logical | 3.57378322539e-05 | 0 |
| Serial N=1 native four-warp | 3.57378322539e-05 | 0 |

`logical_warp_validation.csv` contains all 324 per-case/configuration checks, including direct experimental-versus-native comparison. The benchmark executable first repeats the full validation suite and refuses to benchmark on any experimental/native4 bit mismatch or CPU accuracy failure. Its validation lines matched the standalone validation run exactly.

Compute Sanitizer `memcheck` and `synccheck` each reported **0 errors**; `racecheck` reported **0 hazards, 0 errors, 0 warnings**. All three ran the full validation suite, and their numerical CHECK lines matched the uninstrumented run exactly. Timing was performed only after those separate processes completed, without sanitizer instrumentation.

## Resources and spilling

Compiled and measured on NVIDIA GeForce RTX 5090, SM 120, CUDA 13.3.73, driver 610.43.02, using `-std=c++17 -O3 -arch=sm_120` and default FMA behavior. Ptxas `-v` output is saved in `logical_warp_build.log`; runtime `cudaFuncGetAttributes` confirms the register, local-memory and static shared-memory counts.

| N=5 configuration | Registers/thread | Local bytes/thread (stack) | Static shared bytes/block | Spill stores | Spill loads |
|---|---:|---:|---:|---:|---:|
| Native 4/4 | 40 | 40 | 3840 | 0 bytes | 0 bytes |
| Native 2/2 | 40 | 40 | 1280 | 0 bytes | 0 bytes |
| Experimental 2/4 | 40 | 80 | 3840 | 0 bytes | 0 bytes |

**Zero register spilling does not mean zero local-memory use.** The compiler reports stack/local storage for these array-based accumulators, doubled per physical thread in the experimental kernel. The reported register count did not increase, but local storage did. No attempt was made to scalarize arrays, unroll more loops, limit registers or alter allocation. These reports alone do not quantify the runtime cost attributable to each resource.

## Timing methodology

For each of the same 108 inputs, each configuration receives 50 direct warmup launches followed by five warmup graph replays of 100 identical sequential kernel launches (550 warmup kernels per configuration/case). A captured 100-node CUDA graph avoids CPU submission gaps between very short kernels. Graph creation/instantiation, allocation, input copies, validation and printing are outside event intervals.

Each of 31 measurement rounds times a single graph replay using CUDA events on a nonblocking stream, synchronizes the stop event, and divides elapsed microseconds by 100. Configuration order rotates each round. The per-case median of these 31 **amortized per-kernel** samples is saved in `logical_warp_benchmark.csv`, along with min/max. All 10,044 raw event samples are in `logical_warp_timing_samples.csv`.

The table below reports the median of all 186 samples per shape/configuration (31 rounds times three seeds times two patterns), in microseconds. Graph scheduling overhead remains in the measurements; they are warmed repeated-input kernel latencies, not end-to-end application latencies or isolated cold-cache launches. Inputs are repeatedly reused and may reside in cache. GPU clocks were not locked. Small M (at most 65) and this FP32 code limit conclusions about large llama.cpp workloads.

| M | K | Native 4/4 median us | Native 2/2 median us | Experimental 2/4 median us | Experimental / native 4/4 | Experimental / native 2/2 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 2.344 | 3.572 | 3.939 | 1.68x | 1.10x |
| 1 | 4096 | 6.095 | 11.058 | 12.010 | 1.97x | 1.09x |
| 1 | 16384 | 20.694 | 39.791 | 43.293 | 2.09x | 1.09x |
| 2 | 1024 | 2.243 | 3.348 | 4.595 | 2.05x | 1.37x |
| 2 | 4096 | 6.131 | 10.916 | 15.472 | 2.52x | 1.42x |
| 2 | 16384 | 21.338 | 40.989 | 59.012 | 2.77x | 1.44x |
| 3 | 1024 | 2.262 | 3.388 | 4.618 | 2.04x | 1.36x |
| 3 | 4096 | 6.213 | 10.936 | 15.513 | 2.50x | 1.42x |
| 3 | 16384 | 21.421 | 41.000 | 58.981 | 2.75x | 1.44x |
| 17 | 1024 | 2.440 | 3.592 | 4.987 | 2.04x | 1.39x |
| 17 | 4096 | 6.624 | 11.642 | 16.670 | 2.52x | 1.43x |
| 17 | 16384 | 22.793 | 43.591 | 63.097 | 2.77x | 1.45x |
| 64 | 1024 | 2.508 | 3.676 | 5.140 | 2.05x | 1.40x |
| 64 | 4096 | 6.645 | 11.744 | 16.821 | 2.53x | 1.43x |
| 64 | 16384 | 22.988 | 43.856 | 63.467 | 2.76x | 1.45x |
| 65 | 1024 | 2.466 | 3.655 | 5.120 | 2.08x | 1.40x |
| 65 | 4096 | 6.645 | 11.745 | 16.843 | 2.53x | 1.43x |
| 65 | 16384 | 22.964 | 43.775 | 63.476 | 2.76x | 1.45x |

Experimental/native4 latency ratios range from **1.68x to 2.77x**; experimental/native2 ratios range from **1.09x to 1.45x**. The mapping has a substantial cost here. Timing alone does not isolate how much is due to sequential execution of logical chains, local-memory traffic, instruction scheduling or occupancy.

## What this establishes

For the tested inputs and compiler/GPU, physical warp count can be decoupled from the logical floating-point accumulation order: two physical warps reproduce native four-warp results exactly when they retain all four independent logical chains and the same merge/shuffle sequence. Merely using two physical warps does not necessarily force native-two-warp numerical results.

The native 2/2 kernel changes the logical K partition and reduction grouping, and still disagrees. The experimental 2/4 kernel changes physical execution while preserving both logical partitioning and reduction grouping, and agrees. This is stronger evidence that the grouping of arithmetic operations, rather than the physical warp count alone, is the relevant numerical mechanism in this simplified FP32 experiment. It still does not separately measure per-thread accumulation rounding versus cross-warp merge rounding.

It is not a proof for all inputs, compilers or GPUs, a reproduction of quantized llama.cpp, or a fix for issue #28111. The measurements establish no acceptable-performance solution: this particular unoptimized implementation is slower than both native alternatives. Whether a different implementation could retain the order with acceptable performance remains open; no such optimization was attempted.

## Build and run

Run from the repository root. This standalone source includes both old sources and supplies its own main; do not link it with main.cpp or separately compiled old sources.

```sh
nvcc -std=c++17 -O3 -arch=sm_120 -Xptxas=-v \
  cuda/warp_maumul/logical_warp_experiment.cu \
  -o /tmp/mmvq_logical_warp_test \
  > cuda/warp_maumul/logical_warp_build.log 2>&1
/tmp/mmvq_logical_warp_test --validate > cuda/warp_maumul/logical_warp_validation.log
compute-sanitizer --tool memcheck --error-exitcode 2 /tmp/mmvq_logical_warp_test --validate > cuda/warp_maumul/logical_warp_memcheck.log 2>&1
compute-sanitizer --tool racecheck --error-exitcode 2 /tmp/mmvq_logical_warp_test --validate > cuda/warp_maumul/logical_warp_racecheck.log 2>&1
compute-sanitizer --tool synccheck --error-exitcode 2 /tmp/mmvq_logical_warp_test --validate > cuda/warp_maumul/logical_warp_synccheck.log 2>&1
/tmp/mmvq_logical_warp_test --benchmark > cuda/warp_maumul/logical_warp_benchmark.log
python3 cuda/warp_maumul/logical_warp_report.py
```
