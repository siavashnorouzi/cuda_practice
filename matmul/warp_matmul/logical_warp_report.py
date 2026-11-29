"""Summarize the saved logical-warp experiment; never modify prior experiments."""
from pathlib import Path
import collections
import csv
import hashlib
import json
import statistics

root = Path(__file__).resolve().parent
names = ['native4', 'native2', 'physical2_logical4']
labels = ['Native 4 physical / 4 logical', 'Native 2 physical / 2 logical', 'Experimental 2 physical / 4 logical']
checks = [r for r in csv.reader((root/'logical_warp_validation.log').read_text().splitlines()) if r[0]=='CHECK' and r[1]!='config']
bench_rows = list(csv.reader((root/'logical_warp_benchmark.log').read_text().splitlines()))
bench = [r for r in bench_rows if r[0]=='BENCH' and r[1]!='config']
timings = [r for r in bench_rows if r[0]=='TIMING' and r[1]!='config']
assert len(checks)==324 and len(bench)==324 and len(timings)==10044
for filename, digest in json.loads((root/'logical_warp_preserved_sha256.json').read_text()).items():
    assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==digest, filename
validation_lines = [l for l in (root/'logical_warp_validation.log').read_text().splitlines() if l.startswith('CHECK,')]
for tool in ['memcheck','racecheck','synccheck']:
    lines = (root/f'logical_warp_{tool}.log').read_text().splitlines()
    assert [l for l in lines if l.startswith('CHECK,')]==validation_lines
    assert any('SUMMARY:' in l and ('0 errors' in l) for l in lines)
assert [l for l in (root/'logical_warp_benchmark.log').read_text().splitlines() if l.startswith('CHECK,')]==validation_lines

# Check that the native comparisons exactly reproduce the saved second experiment.
old = {}
for r in csv.reader((root/'reduction_order_results.csv').read_text().splitlines()):
    if r[0]=='RESULT' and r[1] in ['lane_merge_original','lane_merge_forced4']:
        old[(r[1],*r[2:6])]=r
for r in checks:
    assert int(r[13])==0 and int(r[15])==0
    if r[1] in ['native4','physical2_logical4']:
        assert int(r[7])==int(r[10])==0
    if r[1]=='native2':
        prior=old[('lane_merge_original',*r[2:6])]
        assert r[7]==prior[6] and r[8]==prior[8] and r[9]==prior[10]
        assert r[14]==prior[14] and r[16]==prior[13]
    if r[1]=='native4':
        prior=old[('lane_merge_forced4',*r[2:6])]
        assert r[14]==prior[14]

for tag, filename, rows in [('CHECK','logical_warp_validation.csv',checks), ('BENCH','logical_warp_benchmark.csv',bench), ('TIMING','logical_warp_timing_samples.csv',timings)]:
    source_rows = list(csv.reader((root/('logical_warp_validation.log' if tag=='CHECK' else 'logical_warp_benchmark.log')).read_text().splitlines()))
    header=next(r for r in source_rows if r[0]==tag and r[1]=='config')
    with (root/filename).open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(header);writer.writerows(rows)

t = '''# Two physical warps emulating four logical warps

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
'''
for name,label in zip(names,labels):
    rs=[r for r in checks if r[1]==name]
    t+=f'| {label} | {sum(int(r[6]) for r in rs)} | {sum(int(r[7]) for r in rs)} | {sum(int(r[10]) for r in rs)} | {max(float(r[8]) for r in rs):.12g} | {max(int(r[9]) for r in rs)} |\n'
t+='''
Max absolute and ULP differences against native 4/4 are also zero for the experimental configuration. Native 2/2 has the same differences against native 4/4 as against serial, since native 4/4 matches serial exactly. The large ULP distance for native 2/2 includes near-zero cancellation cases; it is not a large absolute-error claim.

CPU validation uses double products/sums and the unchanged condition-aware tolerance `abs(gpu-ref) <= 1e-6 + 2e-6*sum(abs(double(A)*double(B)))`. Every output must be finite. All three N=5 configurations and the serial reference passed every case.

| Configuration | Max absolute CPU error | CPU failures |
|---|---:|---:|
'''
for name,label in zip(names,labels):
    rs=[r for r in checks if r[1]==name]
    t+=f'| {label} | {max(float(r[14]) for r in rs):.12g} | {sum(int(r[13]) for r in rs)} |\n'
t+=f'| Serial N=1 native four-warp | {max(float(r[16]) for r in checks):.12g} | 0 |\n'
t+='''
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
'''
group=collections.defaultdict(list)
for r in timings:group[int(r[2]),int(r[3]),r[1]].append(float(r[7]))
ratios4=[];ratios2=[]
for m,k in sorted(set((key[0],key[1]) for key in group)):
    v=[statistics.median(group[m,k,n]) for n in names]
    ratios4.append(v[2]/v[0]);ratios2.append(v[2]/v[1])
    t+=f'| {m} | {k} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | {v[2]/v[0]:.2f}x | {v[2]/v[1]:.2f}x |\n'
t+=f'''
Experimental/native4 latency ratios range from **{min(ratios4):.2f}x to {max(ratios4):.2f}x**; experimental/native2 ratios range from **{min(ratios2):.2f}x to {max(ratios2):.2f}x**. The mapping has a substantial cost here. Timing alone does not isolate how much is due to sequential execution of logical chains, local-memory traffic, instruction scheduling or occupancy.

## What this establishes

For the tested inputs and compiler/GPU, physical warp count can be decoupled from the logical floating-point accumulation order: two physical warps reproduce native four-warp results exactly when they retain all four independent logical chains and the same merge/shuffle sequence. Merely using two physical warps does not necessarily force native-two-warp numerical results.

The native 2/2 kernel changes the logical K partition and reduction grouping, and still disagrees. The experimental 2/4 kernel changes physical execution while preserving both logical partitioning and reduction grouping, and agrees. This is stronger evidence that the grouping of arithmetic operations, rather than the physical warp count alone, is the relevant numerical mechanism in this simplified FP32 experiment. It still does not separately measure per-thread accumulation rounding versus cross-warp merge rounding.

It is not a proof for all inputs, compilers or GPUs, a reproduction of quantized llama.cpp, or a fix for issue #28111. The measurements establish no acceptable-performance solution: this particular unoptimized implementation is slower than both native alternatives. Whether a different implementation could retain the order with acceptable performance remains open; no such optimization was attempted.

## Build and run

Run from the repository root. This standalone source includes both old sources and supplies its own main; do not link it with main.cpp or separately compiled old sources.

```sh
nvcc -std=c++17 -O3 -arch=sm_120 -Xptxas=-v \\
  cuda/warp_maumul/logical_warp_experiment.cu \\
  -o /tmp/mmvq_logical_warp_test \\
  > cuda/warp_maumul/logical_warp_build.log 2>&1
/tmp/mmvq_logical_warp_test --validate > cuda/warp_maumul/logical_warp_validation.log
compute-sanitizer --tool memcheck --error-exitcode 2 /tmp/mmvq_logical_warp_test --validate > cuda/warp_maumul/logical_warp_memcheck.log 2>&1
compute-sanitizer --tool racecheck --error-exitcode 2 /tmp/mmvq_logical_warp_test --validate > cuda/warp_maumul/logical_warp_racecheck.log 2>&1
compute-sanitizer --tool synccheck --error-exitcode 2 /tmp/mmvq_logical_warp_test --validate > cuda/warp_maumul/logical_warp_synccheck.log 2>&1
/tmp/mmvq_logical_warp_test --benchmark > cuda/warp_maumul/logical_warp_benchmark.log
python3 cuda/warp_maumul/logical_warp_report.py
```
'''
(root/'LOGICAL_WARPS.md').write_text(t)
print('Verified preservation, bitwise invariance, CPU accuracy, sanitizer agreement, and benchmark validation. Wrote report and CSVs.')
