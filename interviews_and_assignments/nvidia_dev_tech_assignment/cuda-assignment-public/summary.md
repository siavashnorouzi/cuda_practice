# CUDA Kernel Optimization Summary


## Problem
The original kernel suffered from severe warp divergence due to per-lane modulo branching on SFU-heavy math operations, causing path replay and poor SFU utilization. 
In addition, the launch configuration provided extremely low parallelism, with only a single warp active per SM, resulting in a very slow runtime.

## Optimization
I first restructured the launch configuration to increase occupancy and parallelism, which significantly improved performance by enabling better SFU latency hiding even before eliminating divergence. 
On a Geforce RTX 5090, this change alone brought down the runtime from 10ms to 1.5ms.
I then further optimized the kernel by restructuring the computation so that each thread processes a group of four adjacent columns and executes all four math operations unconditionally, eliminating warp divergence
and masked execution. The launch configuration was updated to align thread semantics with this grouping, improving per-warp efficiency and overall performance and reducing the runtime further to 1.2ms.


## Results
Performance was measured on a GeForce RTX 5090:
- Original runtime: ~10 ms
- After increasing occupancy and parallelism: ~1.5 ms 
- After eliminating warp divergence: ~1.2 ms