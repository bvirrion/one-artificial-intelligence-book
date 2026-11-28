# Book 7 definition map (term -> defining chapter)

| term | chapter |
|---|---|
| 2:4 sparsity | 13-quantised-and-sparse-operations |
| accelerator | 04-tpus-and-other-accelerators |
| accumulator (of a kernel) | 13-quantised-and-sparse-operations |
| asynchronous execution | 03-gpu-architecture |
| autocast | 06-number-formats-and-mixed-precision |
| autotuning | 10-triton |
| bank conflict | 03-gpu-architecture |
| barrier (of a thread block) | 09-cuda-basics |
| benchmark warm-up | 01-what-a-training-step-costs |
| bfloat16 | 06-number-formats-and-mixed-precision |
| bisection bandwidth | 22-topology-and-collective-cost |
| BLAS | 12-matrix-multiply-kernels |
| block skipping | 11-flashattention |
| block-scaled format | 13-quantised-and-sparse-operations |
| blocking (for a cache) | 12-matrix-multiply-kernels |
| break-even step count | 07-project-speed-up-a-training-step |
| buffer donation | 16-xla-and-jax |
| cache hit | 02-cpus-caches-and-simd |
| cache line | 02-cpus-caches-and-simd |
| cache miss | 02-cpus-caches-and-simd |
| caching allocator | 18-scheduling-and-memory-allocation |
| canonicalisation (of an IR) | 17-mlir-and-lowering |
| cgroup | 23-linux-for-accelerators |
| command queue | 03-gpu-architecture |
| common-subexpression elimination | 15-graphs-and-tracing |
| compilation cache | 16-xla-and-jax |
| compiler pass | 15-graphs-and-tracing |
| computation capture | 15-graphs-and-tracing |
| compute capability | 09-cuda-basics |
| compute-bound | 05-memory-bandwidth-and-arithmetic-intensity |
| compute-communication overlap | 24-performance-modelling |
| constant folding | 15-graphs-and-tracing |
| core pinning | 23-linux-for-accelerators |
| cost per run | 27-cost-per-run-and-per-token |
| cost per useful FLOP | 27-cost-per-run-and-per-token |
| critical path (of a circuit) | 25-chip-design-for-ml-engineers |
| CUDA | 09-cuda-basics |
| CUDA stream | 09-cuda-basics |
| custom operator | 19-inside-an-ml-framework |
| data race | 09-cuda-basics |
| data-dependent control flow | 15-graphs-and-tracing |
| dataflow (of an accelerator) | 04-tpus-and-other-accelerators |
| dead-code elimination | 15-graphs-and-tracing |
| dialect (of MLIR) | 17-mlir-and-lowering |
| dispatch key | 19-inside-an-ml-framework |
| dispatcher | 19-inside-an-ml-framework |
| double buffering | 04-tpus-and-other-accelerators |
| dynamic loss scaling | 06-number-formats-and-mixed-precision |
| dynamic range (of a number format) | 06-number-formats-and-mixed-precision |
| eager execution | 15-graphs-and-tracing |
| epilogue fusion | 20-project-a-tiny-tensor-compiler |
| facility power | 26-data-centres-and-power |
| fake tensor | 19-inside-an-ml-framework |
| fat tree | 22-topology-and-collective-cost |
| first-touch policy | 23-linux-for-accelerators |
| flame graph | 08-profilers |
| FlashAttention | 11-flashattention |
| float16 | 06-number-formats-and-mixed-precision |
| float8 | 06-number-formats-and-mixed-precision |
| fused multiply-add | 02-cpus-caches-and-simd |
| fusion | 16-xla-and-jax |
| GEMM | 12-matrix-multiply-kernels |
| GPU | 03-gpu-architecture |
| GPU core | 03-gpu-architecture |
| GPU memory | 03-gpu-architecture |
| graph break | 15-graphs-and-tracing |
| grid (of a kernel) | 03-gpu-architecture |
| guard (of a compiled graph) | 15-graphs-and-tracing |
| hardware FLOP utilisation | 05-memory-bandwidth-and-arithmetic-intensity |
| hardware prefetcher | 02-cpus-caches-and-simd |
| hardware-software co-design | 25-chip-design-for-ml-engineers |
| hierarchical all-reduce | 22-topology-and-collective-cost |
| high-bandwidth memory | 03-gpu-architecture |
| HLO | 16-xla-and-jax |
| host (of an accelerator) | 03-gpu-architecture |
| huge page | 23-linux-for-accelerators |
| incast | 21-interconnects |
| InfiniBand | 21-interconnects |
| interleaved benchmark | 07-project-speed-up-a-training-step |
| intermediate representation | 15-graphs-and-tracing |
| IO-aware algorithm | 11-flashattention |
| IT power | 26-data-centres-and-power |
| kernel (on an accelerator) | 03-gpu-architecture |
| kernel bypass | 21-interconnects |
| kernel launch | 03-gpu-architecture |
| kernel launch overhead | 03-gpu-architecture |
| latency hiding | 03-gpu-architecture |
| layout conversion | 17-mlir-and-lowering |
| LLVM IR | 17-mlir-and-lowering |
| load mask | 10-triton |
| logic synthesis | 25-chip-design-for-ml-engineers |
| loss scaling | 06-number-formats-and-mixed-precision |
| low-bit packing | 13-quantised-and-sparse-operations |
| lowering | 17-mlir-and-lowering |
| machine balance | 05-memory-bandwidth-and-arithmetic-intensity |
| macro placement | 25-chip-design-for-ml-engineers |
| master weights | 06-number-formats-and-mixed-precision |
| matrix unit | 04-tpus-and-other-accelerators |
| max-min fair sharing | 21-interconnects |
| memory bandwidth | 05-memory-bandwidth-and-arithmetic-intensity |
| memory coalescing | 03-gpu-architecture |
| memory hierarchy | 02-cpus-caches-and-simd |
| memory latency | 02-cpus-caches-and-simd |
| memory planning | 18-scheduling-and-memory-allocation |
| memory traffic | 05-memory-bandwidth-and-arithmetic-intensity |
| memory wall | 05-memory-bandwidth-and-arithmetic-intensity |
| memory-bound | 05-memory-bandwidth-and-arithmetic-intensity |
| micro-kernel | 12-matrix-multiply-kernels |
| mixed precision | 06-number-formats-and-mixed-precision |
| MLIR | 17-mlir-and-lowering |
| model FLOP utilisation | 05-memory-bandwidth-and-arithmetic-intensity |
| network diameter | 22-topology-and-collective-cost |
| network topology | 22-topology-and-collective-cost |
| NUMA | 23-linux-for-accelerators |
| NVLink | 21-interconnects |
| occupancy | 03-gpu-architecture |
| on-chip memory | 04-tpus-and-other-accelerators |
| online softmax | 11-flashattention |
| OOM killer | 23-linux-for-accelerators |
| operation schedule | 18-scheduling-and-memory-allocation |
| operator (of a framework) | 01-what-a-training-step-costs |
| operator registry | 19-inside-an-ml-framework |
| operator schema | 19-inside-an-ml-framework |
| oversubscription ratio | 22-topology-and-collective-cost |
| packing (of a matrix) | 12-matrix-multiply-kernels |
| page fault | 23-linux-for-accelerators |
| page-locked memory | 09-cuda-basics |
| PCI Express | 21-interconnects |
| peak compute | 05-memory-bandwidth-and-arithmetic-intensity |
| peak live memory | 18-scheduling-and-memory-allocation |
| performance model | 24-performance-modelling |
| pipeline bubble | 24-performance-modelling |
| place and route | 25-chip-design-for-ml-engineers |
| power capping | 26-data-centres-and-power |
| power usage effectiveness | 26-data-centres-and-power |
| profiler overhead | 08-profilers |
| program instance (of a Triton kernel) | 10-triton |
| PTX | 09-cuda-basics |
| RDMA | 21-interconnects |
| recompilation | 15-graphs-and-tracing |
| register blocking | 12-matrix-multiply-kernels |
| register spill | 09-cuda-basics |
| register-transfer level | 25-chip-design-for-ml-engineers |
| rematerialisation | 18-scheduling-and-memory-allocation |
| RoCE | 21-interconnects |
| roofline plot | 05-memory-bandwidth-and-arithmetic-intensity |
| round to nearest even | 06-number-formats-and-mixed-precision |
| sampling profiler | 08-profilers |
| SASS | 09-cuda-basics |
| saturating arithmetic | 13-quantised-and-sparse-operations |
| scale-up domain | 21-interconnects |
| selective recomputation | 18-scheduling-and-memory-allocation |
| self time | 01-what-a-training-step-costs |
| set-associative cache | 02-cpus-caches-and-simd |
| shared memory (of a GPU) | 03-gpu-architecture |
| SIMD | 02-cpus-caches-and-simd |
| SIMT | 03-gpu-architecture |
| simultaneous multithreading | 23-linux-for-accelerators |
| spatial locality | 02-cpus-caches-and-simd |
| StableHLO | 16-xla-and-jax |
| static argument | 16-xla-and-jax |
| step time | 01-what-a-training-step-costs |
| stochastic rounding | 06-number-formats-and-mixed-precision |
| streaming multiprocessor | 03-gpu-architecture |
| subnormal number | 06-number-formats-and-mixed-precision |
| symbolic tracing | 15-graphs-and-tracing |
| synchronisation point | 08-profilers |
| systolic array | 04-tpus-and-other-accelerators |
| tape-out | 25-chip-design-for-ml-engineers |
| temporal locality | 02-cpus-caches-and-simd |
| tensor core | 04-tpus-and-other-accelerators |
| tensor lifetime | 18-scheduling-and-memory-allocation |
| testbench | 25-chip-design-for-ml-engineers |
| thermal design power | 26-data-centres-and-power |
| thread block | 03-gpu-architecture |
| tile | 10-triton |
| time attribution | 01-what-a-training-step-costs |
| timeline | 08-profilers |
| timing closure | 25-chip-design-for-ml-engineers |
| torus (network) | 22-topology-and-collective-cost |
| TPU | 04-tpus-and-other-accelerators |
| tracing (of programs) | 15-graphs-and-tracing |
| tracing profiler | 08-profilers |
| translation lookaside buffer | 23-linux-for-accelerators |
| Triton | 10-triton |
| vector register | 02-cpus-caches-and-simd |
| vectorisation | 02-cpus-caches-and-simd |
| warp | 03-gpu-architecture |
| warp divergence | 03-gpu-architecture |
| warp shuffle | 09-cuda-basics |
| weight-stationary dataflow | 04-tpus-and-other-accelerators |
| working set | 02-cpus-caches-and-simd |
| XLA | 16-xla-and-jax |
| zero-copy transfer | 21-interconnects |
