# FP32 MMVQ batch-invariance experiment

Actual run: NVIDIA GeForce RTX 5090, SM 120, CUDA toolkit 13.3.73, driver 610.43.02.

Build and run from the repository root:

```sh
nvcc -std=c++17 -O3 -arch=sm_120 cuda/warp_maumul/source.cu cuda/warp_maumul/main.cpp -o /tmp/mmvq_batch_test
/tmp/mmvq_batch_test > cuda/warp_maumul/batch_invariance_results.log
```

One binary contains all three template configurations, compiled with identical flags. No fast-math flag is used; nvcc's default FMA behavior is retained. The kernel change is a defaulted `NWarps` template parameter and a static assertion; K partitioning, FP32 accumulation, shuffle-down reduction, shared-memory reduction, row blocking and output indexing are preserved. The existing unused XOR helper is not used by this kernel.

Serial launches use five contiguous packed K-by-1 columns and separate output slices, then are reassembled into row-major M-by-5 order on the host. Batched launches use the original row-major K-by-5 input. Every launch and synchronization is checked for CUDA errors.

Inputs: seeds 1, 1234, 8675309, each with a mixed-sign random case and a cancellation case. MT19937 integers are explicitly mapped to FP32 values in [-1,1). Cancellation pairs duplicate adjacent A values and make adjacent B values approximately opposite, with a random perturbation scaled by 2^-12. Identical A/B buffers are reused across configurations. Odd M values exercise the partial final two-row block in N=5; N=1 uses one row per block.

## Bitwise mismatch counts

Each row aggregates three seeds and two patterns (six trials). Each trial checks all five columns. Detailed per-trial metrics are in `batch_invariance_results.csv`; the log includes the first ten mismatches **per trial/configuration**, with coordinates, nine significant digit FP32 values, hex bits and ULP distance.

| M | K | Elements compared per configuration | Original (4/2) | Forced 4 (4/4) | Forced 2 (2/2) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 30 | 24 | 0 | 0 |
| 1 | 4096 | 30 | 26 | 0 | 0 |
| 1 | 16384 | 30 | 28 | 0 | 0 |
| 2 | 1024 | 60 | 51 | 0 | 0 |
| 2 | 4096 | 60 | 55 | 0 | 0 |
| 2 | 16384 | 60 | 59 | 0 | 0 |
| 3 | 1024 | 90 | 79 | 0 | 0 |
| 3 | 4096 | 90 | 74 | 0 | 0 |
| 3 | 16384 | 90 | 86 | 0 | 0 |
| 17 | 1024 | 510 | 439 | 0 | 0 |
| 17 | 4096 | 510 | 465 | 0 | 0 |
| 17 | 16384 | 510 | 472 | 0 | 0 |
| 64 | 1024 | 1920 | 1659 | 0 | 0 |
| 64 | 4096 | 1920 | 1728 | 0 | 0 |
| 64 | 16384 | 1920 | 1826 | 0 | 0 |
| 65 | 1024 | 1950 | 1695 | 0 | 0 |
| 65 | 4096 | 1950 | 1780 | 0 | 0 |
| 65 | 16384 | 1950 | 1844 | 0 | 0 |

## Aggregate numerical results

| Configuration | Mismatches / elements | Max absolute error | Max relative error | Max ULP distance |
|---|---:|---:|---:|---:|
| original | 12390 / 13680 | 5.34057617188e-05 | 1.59615384615 | 1850212353 |
| forced4 | 0 / 13680 | 0 | 0 | 0 |
| forced2 | 0 / 13680 | 0 | 0 | 0 |

Relative error is abs(serial-batch)/max(abs(serial),abs(batch)), defined as zero if both are zero. ULP distance is the distance between monotonic sign-adjusted FP32 bit encodings for finite values (the two signed zeros are adjacent). Bitwise comparison uses the original uint32 encodings, including signed zero. Large relative errors and ULP distances occur for almost-cancelled outputs near zero; they must be read alongside absolute error.

CPU validation uses double-precision products and accumulation over the exact FP32 inputs, separately for every output. Both serial and batched outputs must be finite and satisfy:

`abs(gpu - reference) <= 1e-6 + 2e-6 * sum_k(abs(double(A)*double(B)))`.

This condition-aware absolute tolerance allows FP32 summation error for long, cancelling dot products without relying on an unstable relative error against a near-zero reference. It is a numerical sanity check, separate from the strict bitwise invariance criterion. All 324 configuration/trial runs passed for both serial and batched outputs; any CPU failure makes the executable fail.

original: maximum absolute CPU-reference error, serial 3.76451808867e-05, batched 5.47469902443e-05.

forced4: maximum absolute CPU-reference error, serial 3.76451808867e-05, batched 3.76451808867e-05.

forced2: maximum absolute CPU-reference error, serial 5.47469902443e-05, batched 5.47469902443e-05.

## First ten mismatches in execution order

```text
MISMATCH original M=1 K=1024 seed=1 pattern=random (0,0) serial=-4.87714481 batch=-4.87714386 bits=0xc09c1192/0xc09c1190 ulp=2
MISMATCH original M=1 K=1024 seed=1 pattern=random (0,1) serial=-1.83043385 batch=-1.83043289 bits=0xbfea4ba8/0xbfea4ba0 ulp=8
MISMATCH original M=1 K=1024 seed=1 pattern=random (0,3) serial=-8.17532063 batch=-8.17532158 bits=0xc102ce1d/0xc102ce1e ulp=1
MISMATCH original M=1 K=1024 seed=1 pattern=random (0,4) serial=9.34971237 batch=9.34971046 bits=0x4115986c/0x4115986a ulp=2
MISMATCH original M=1 K=1024 seed=1 pattern=cancellation (0,0) serial=-0.00465220213 batch=-0.00465202332 bits=0xbb987180/0xbb987000 ulp=384
MISMATCH original M=1 K=1024 seed=1 pattern=cancellation (0,1) serial=-0.00124871731 batch=-0.00124931335 bits=0xbaa3ac00/0xbaa3c000 ulp=5120
MISMATCH original M=1 K=1024 seed=1 pattern=cancellation (0,2) serial=-0.00494885445 batch=-0.00494861603 bits=0xbba22a00/0xbba22800 ulp=512
MISMATCH original M=1 K=1024 seed=1 pattern=cancellation (0,3) serial=0.00234150887 batch=0.00234031677 bits=0x3b197400/0x3b196000 ulp=5120
MISMATCH original M=1 K=1024 seed=1 pattern=cancellation (0,4) serial=-0.00401210785 batch=-0.00401496887 bits=0xbb837800/0xbb839000 ulp=6144
MISMATCH original M=1 K=1024 seed=1234 pattern=random (0,2) serial=2.15130329 batch=2.1513021 bits=0x4009aef4/0x4009aeef ulp=5
```

## Interpretation

Changing the number of warps is sufficient to produce batch-dependent FP32 results in this kernel without quantization. It changes the K stride from 128 to 64, thereby changing which products are rounded together in each thread's sequential accumulation, and changes the final cross-warp sum from four partials to two. FP32 addition is not associative. This experiment does not separate the contribution of K partitioning from that of the final reduction, since both are consequences of the requested warp-count change.

Forcing either common warp count restored bitwise invariance for every tested shape, seed and pattern, despite the retained N-dependent row blocking. This is evidence for the proposed numerical mechanism in the simplified kernel, not a proof of invariance for every possible input/compiler/GPU.

The [llama.cpp issue #28111](https://github.com/ggml-org/llama.cpp/issues/28111) reports IQ-quantized failures beginning at n=5 and comments report invariance after forcing equal warp counts. This FP32 experiment demonstrates that quantization is not necessary for this mechanism. It does not establish the complete root cause in the real quantized kernel, reproduce its exact arithmetic, prove a performance-neutral fix, or resolve that issue.

Additional validation: `compute-sanitizer --tool memcheck --error-exitcode 2 /tmp/mmvq_batch_test` completed the entire suite with `ERROR SUMMARY: 0 errors`.
