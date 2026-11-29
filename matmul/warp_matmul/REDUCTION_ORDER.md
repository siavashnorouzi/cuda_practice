# FP32 MMVQ reduction-order comparison

The baseline `source.cu`, `main.cpp`, original report and original results are unchanged. The new standalone `reduction_order_experiment.cu` includes `source.cu` to run the baseline directly, adds `matmul_mmvq_lane_merge`, and copies the existing test harness with only function, launcher and configuration names changed. The copied harness was checked against that exact transformation. This keeps all input generation, CPU reference, tolerances, layout, bit comparison and reporting identical. Separate harness invocations regenerate identical input bits from the same seeds.

Actual execution: NVIDIA GeForce RTX 5090 (SM 120), CUDA 13.3.73, driver 610.43.02. All six specializations use the same compilation flags, with default FMA behavior and no fast-math.

## Commands

From the repository root:

```sh
nvcc -std=c++17 -O3 -arch=sm_120 cuda/warp_maumul/reduction_order_experiment.cu -o /tmp/mmvq_reduction_test
/tmp/mmvq_reduction_test > cuda/warp_maumul/reduction_order_results.log
compute-sanitizer --tool memcheck --error-exitcode 2 /tmp/mmvq_reduction_test > cuda/warp_maumul/reduction_order_memcheck.log 2>&1
compute-sanitizer --tool racecheck --error-exitcode 2 /tmp/mmvq_reduction_test > cuda/warp_maumul/reduction_order_racecheck.log 2>&1
compute-sanitizer --tool synccheck --error-exitcode 2 /tmp/mmvq_reduction_test > cuda/warp_maumul/reduction_order_synccheck.log 2>&1
```

Do not link this executable with `main.cpp` or a separately compiled `source.cu`: it includes the baseline and supplies its own main. The existing baseline build command continues to work unchanged.

## Reduction structure

Baseline: each warp performs its own shuffle-down reduction (16,8,4,2,1), lane 0 stores its sum, then warp 0/lane 0 sums all warp totals starting from zero in ascending warp order.

Experimental: warps 1 through nwarps-1 store **unreduced thread-local** values in shared memory indexed by warp, column, row and lane. After a block barrier they return. Each lane of warp 0 starts from its own existing `tmp` and adds the same lane from warps 1,2,... in order. Warp 0 then performs the final XOR shuffle reduction (16,8,4,2,1), using the baseline's previously unused XOR helper. Lane r writes row r once, with the existing M bound.

This matches the unfused reduction structure inspected in [llama.cpp mmvq.cu, mul_mat_vec_q](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmvq.cu#L746-L819) and its [FP32 warp_reduce_sum helper](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/common.cuh#L440-L447), read on November 12, 2026. It does not reproduce the quantized vector dots, fusion or the full upstream kernel. These master links can change.

The FP32 accumulation expression, K loop and ownership `k = 32*warp+lane; k += 32*nwarps`, all row/column loops, row blocking, input/output layouts and launch sizes remain the same. Only shared storage and the post-accumulation reduction/write stage differ. No quantization, partition change or optimization was introduced.

## Aggregate serial-versus-batched results

108 input cases per variant/configuration: M = 1,2,3,17,64,65; K = 1024,4096,16384; seeds = 1,1234,8675309; random and cancellation patterns. Serial uses five packed K-by-1 launches and batched uses one K-by-5 launch. All five columns are compared by their uint32 bit encodings.

| Variant / serial-batched warps | Differing / compared | Max absolute error | Max relative error | Max ULP distance |
|---|---:|---:|---:|---:|
| Baseline 4/2 | 12390 / 13680 | 5.34057617188e-05 | 1.59615384615 | 1850212353 |
| Baseline 4/4 | 0 / 13680 | 0 | 0 | 0 |
| Baseline 2/2 | 0 / 13680 | 0 | 0 | 0 |
| Lane merge 4/2 | 11703 / 13680 | 5.53131103516e-05 | 2 | 1849688065 |
| Lane merge 4/4 | 0 / 13680 | 0 | 0 | 0 |
| Lane merge 2/2 | 0 / 13680 | 0 | 0 | 0 |

Relative error and ULP definitions are unchanged from the baseline: relative error divides by the larger output magnitude (zero for two zero outputs), and ULP distance counts monotonic sign-adjusted FP32 encodings, with signed zeros adjacent. Maxima are independent and need not come from the same element. Near-zero cancellation outputs can have enormous ULP distances or opposite signs despite small absolute differences.

The following per-shape mismatch counts aggregate the three seeds and two patterns. Each configuration compares 30*M outputs per shape.

| M | K | Baseline 4/2 | Baseline 4/4 | Baseline 2/2 | Lane merge 4/2 | Lane merge 4/4 | Lane merge 2/2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 24 | 0 | 0 | 24 | 0 | 0 |
| 1 | 4096 | 26 | 0 | 0 | 26 | 0 | 0 |
| 1 | 16384 | 28 | 0 | 0 | 28 | 0 | 0 |
| 2 | 1024 | 51 | 0 | 0 | 44 | 0 | 0 |
| 2 | 4096 | 55 | 0 | 0 | 53 | 0 | 0 |
| 2 | 16384 | 59 | 0 | 0 | 55 | 0 | 0 |
| 3 | 1024 | 79 | 0 | 0 | 74 | 0 | 0 |
| 3 | 4096 | 74 | 0 | 0 | 78 | 0 | 0 |
| 3 | 16384 | 86 | 0 | 0 | 84 | 0 | 0 |
| 17 | 1024 | 439 | 0 | 0 | 402 | 0 | 0 |
| 17 | 4096 | 465 | 0 | 0 | 453 | 0 | 0 |
| 17 | 16384 | 472 | 0 | 0 | 472 | 0 | 0 |
| 64 | 1024 | 1659 | 0 | 0 | 1507 | 0 | 0 |
| 64 | 4096 | 1728 | 0 | 0 | 1658 | 0 | 0 |
| 64 | 16384 | 1826 | 0 | 0 | 1760 | 0 | 0 |
| 65 | 1024 | 1695 | 0 | 0 | 1518 | 0 | 0 |
| 65 | 4096 | 1780 | 0 | 0 | 1651 | 0 | 0 |
| 65 | 16384 | 1844 | 0 | 0 | 1816 | 0 | 0 |

Full per-case mismatch/error/ULP/CPU metrics are in `reduction_order_results.csv`. The log also records the first ten mismatches per case/configuration, with coordinates, FP32 values and hexadecimal bits. The baseline RESULT/MISMATCH lines match the original experiment log exactly, including every detailed value.

## CPU accuracy

All 648 case/configuration runs passed for both serial and batched outputs; every output was finite. The CPU reference uses double products and double accumulation over the exact FP32 inputs. The unchanged test requires:

`abs(gpu-reference) <= 1e-6 + 2e-6 * sum_k(abs(double(A)*double(B)))`.

This is a condition-aware numerical sanity check for cancelling FP32 dot products, separate from the exact invariance test. Actual maximum absolute errors against the CPU reference:

| Variant / warps | Serial vs CPU | Batched vs CPU | CPU failures |
|---|---:|---:|---:|
| Baseline 4/2 | 3.76451808867e-05 | 5.47469902443e-05 | 0 |
| Baseline 4/4 | 3.76451808867e-05 | 3.76451808867e-05 | 0 |
| Baseline 2/2 | 5.47469902443e-05 | 5.47469902443e-05 | 0 |
| Lane merge 4/2 | 3.57378322539e-05 | 5.64196281374e-05 | 0 |
| Lane merge 4/4 | 3.57378322539e-05 | 3.57378322539e-05 | 0 |
| Lane merge 2/2 | 5.64196281374e-05 | 5.64196281374e-05 | 0 |

## Interpretation

Both orders fail bitwise invariance with 4/2 warps and pass every tested case with either common warp count. Thus the baseline's reduce-each-warp-first ordering is not necessary for the failure: the upstream-style merge-corresponding-lanes-first ordering also exhibits it without quantization.

The second order has 687 fewer mismatches in aggregate (11,703 vs 12,390), but a slightly larger maximum serial/batch absolute difference (5.53131e-5 vs 5.34058e-5). The ULP maximum also changes. Fewer bitwise mismatches do not imply greater numerical accuracy: CPU-reference errors change in both directions across configurations. These counts measure disagreement, not which answer is more accurate.

Changing warps still changes which products enter each thread-local sequential accumulation, and also changes the number of cross-warp partials combined before the final shuffle. Moving the reduction stage does not remove either source of warp-count-dependent rounding. The experiment does not isolate K-partition rounding from cross-warp rounding, since both vary with the warp count; it cannot attribute the differences solely to one stage.

The second variant also intentionally adopts upstream's XOR shuffle and lane-r writer rather than the baseline's shuffle-down and lane-0 writer. Therefore differences between variants describe the complete two reduction orders requested here, not an isolated measurement of only moving the cross-warp merge. No diagnostic third kernel was added.

For [llama.cpp issue #28111](https://github.com/ggml-org/llama.cpp/issues/28111), the observations support warp-count-dependent floating-point grouping as a sufficient possible mechanism even with a closer reduction-order model. They show that quantization and the baseline-specific reduction tree are unnecessary to produce this class of behavior. They do not prove the real quantized kernel's complete root cause, establish universal invariance for equal warp counts, identify a performance-neutral fix, or resolve the issue.

## Baseline preservation

SHA-256 checks after adding the experiment:

```text
source.cu dbc2b97d8b1e6909b25a4f4b4e60947fca6a73c708e38dd8d3a31bab7f0144c3
main.cpp  23b29c719b67919cbf0f5299a7b23b62112b1034c34ad5b1c24d21e139e32c1e
```

These match the checksums recorded before any edits in this continuation.

## Compute Sanitizer

All three tools completed the full 648-run suite successfully. Numerical RESULT/MISMATCH lines from each instrumented run match the uninstrumented run exactly.

```text
memcheck: ========= ERROR SUMMARY: 0 errors
racecheck: ========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
synccheck: ========= ERROR SUMMARY: 0 errors
```
