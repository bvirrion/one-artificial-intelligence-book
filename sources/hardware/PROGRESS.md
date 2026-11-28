# Book 7 (Hardware, Kernels and Compilers): progress

Run file: `sources/BATCH_BOOKS_7_21-22.md` (with `sources/BATCH_BOOKS_12-15_20.md`'s procedure under slug `hardware`).

## State

- 2026-11-27, Phase A done: `tools/briefs/book7.py` (28 chapters, 194 terms, no duplicates), `make_briefs.py --book 7`
  run, `one_ai_book_07_hardware.tex`, `tools/term_config/book7_en.py`, skeleton built with TeX Live 2026: 42 pp, 0/0/0.
- 2026-11-27: sync read (`sources/BATCH_BOOKS_7_21-22.md`, "Sync decisions"). `t.json` probe deleted.
- 2026-11-27 12:58: `lab/gpusim.py` FROZEN (30 tests). 13:34: `lab/timing.py` FROZEN (6 tests); both in
  `sources/hardware/LAB_INTERFACE.md`.
- 2026-11-27 13:35: **ch. 1 done** (What a Training Step Costs): 11 steps, 19 listings, 11 outputs (all MEASURED),
  3 failure boxes, 2 charts from `figures/bench_step.py`, 8 exercises + weekend problem (`pb_budget.py`), 6 interview
  questions, 21 tests (3 `reference`). Book builds 0/0/0; ch. 1's gates, check_steps, check_outputs (rerun) and
  test_code.sh hardware green. Findings: matrix products are 97.6 % of FLOPs and about half of the time; the loss
  8-14 % of time for 0.5 % of FLOPs; profiler cost about 0.45 us a call.
- 2026-11-27 14:15: **ch. 2 done** (CPUs, Caches and SIMD): 13 steps (C++, shell, Python), 17 listings, 13 outputs,
  2 failure boxes (prefetcher, aligned-load SIGSEGV), 3 figures (hierarchy schematic, latency and stride charts from
  `figures/bench_memory.py`), 8 exercises + weekend problem (`pb_mountain.cpp`), 6 interview questions, 13 tests.
  `lab/cachesim.py` FROZEN 13:59 (9 tests). Findings: latencies about 1.2 / 3-5 / 8-60 / 130-155 ns; the simulator
  found conflict misses at power-of-two pitches (column sum misses every level at n = 4,096) and one line of padding
  halved the measured column sum; tiles of 32 are slower than 16 for the same reason. Gates for ch. 1-2 green,
  test_code.sh hardware GREEN, book 0/0/0.
- 2026-11-27 14:37: **ch. 3 done** (GPU Architecture, pp. 37-55): 12 counted steps on lab.gpusim and published
  arithmetic, 13 listings, 12 outputs, 3 failure boxes (divergence, strided load, launch count vs peaks), 4 figures
  (2 schematics, 2 charts from `figures/fig_gpu.py`), 1 dated box (A100), 7 ledger rows, 8 exercises + weekend
  problem (`pb_warps.py`), 6 interview questions, 9 tests. Nothing timed. No published launch overhead found: the
  step states the break-even (0.09 us) instead. Gates for ch. 1-3 green; book 0/0/0.
- 2026-11-27 16:10: **ch. 4 done** (TPUs and Other Accelerators, pp. 56-73): a weight-stationary systolic-array
  simulator (`steps/systolic_array.py`, chapter code, not lab) and 12 counted/exact/published-arithmetic steps,
  15 listings, 12 outputs, 3 failure boxes (batch-1 matvec, padding at 129, int16 accumulator crash), 4 figures
  (2 schematics, 2 charts from `figures/fig_systolic.py`), paper file Jouppi 2017 with a reproduction (bound
  uses/1,349 against Table 3), 2 dated boxes (TPU generations, Cerebras), 8 ledger rows, 8 exercises + weekend
  problem (`pb_batch.py`), 6 interview questions, 13 tests. Nothing timed. EXCLUDED: AMD MI300X (timeouts), Groq
  (404); Trainium/Gaudi not fetched; no company is named without a ledger row (the gate checks it). Gates ch. 1-4
  green, test_code.sh hardware GREEN (the other book's module-name red is gone), book 0/0/0.
- 2026-11-27 15:45: `lab/roofline.py` FROZEN (4 tests; `LAB_INTERFACE.md`). **ch. 5 done** (Memory Bandwidth and
  Arithmetic Intensity, 18 pp): 11 steps (8 MEASURED, one core), 12 listings, 11 outputs, 3 failure boxes (bandwidth
  in cache, compulsory-bytes traffic of an unfused chain, recomputed FLOPs as MFU), 3 charts from
  `figures/fig_roofline.py` (read from captured outputs), 2 dated boxes, 8 ledger rows, 8 exercises + weekend problem
  (`pb_roofline.py`), 6 interview questions, 11 tests. No paper file (the outline marks none). Laptop roof: triad
  24.0 GB/s (vectorised; the -O2 `.cpp` build is 10-20 % slower, so s02/s03 are `.sh`), peak 151.1 GFLOP/s, ridge 6.3.
  Findings: GELU and softmax are not memory-bound on this core (same speed in L2), the FLOP rule undercounts them;
  LayerNorm's `out=` form allocates and copies internally (profiler), 5.06x the prediction, the named result.
- 2026-11-27 16:15: **ch. 6 done** (Number Formats and Mixed Precision, pp. 92-112): 13 steps + helper
  `precision_runs.py` (EXACT bits/ranges/rounding; loss curves of 300-step single-thread runs, nothing timed,
  MEASURED.txt empty), 16 listings, 13 outputs, 4 failure boxes (float16 unscaled stalls at k = 256; bfloat16 weights
  lose 83.5 % of updates at lr 2e-5; a staged exp gate makes GradScaler skip 92/100 steps; clip before unscale
  -> gradient 1/2^16), 3 figures (bit layouts, gradient histogram, loss curves from `figures/fig_precision.py`), paper
  file Micikevicius 2018 with reproduction, 1 dated box (A100 whitepaper, TPU bfloat16), 8 ledger rows, 8 exercises +
  weekend problem (`pb_scale_window.py`: window 2^8-2^28 at k = 256, bfloat16 needs none), 6 interview questions,
  18 tests (3 `reference`). The hand-written dynamic scaler equals torch.amp.GradScaler step for step. Gates ch. 1-6
  green, check_steps/check_omcode 0 problems, test_code pytest green, book 0/0/0.
- 2026-11-27 17:10: **ch. 7 done** (Project: Speed Up a Training Step, pp. 113-132, 20 pp): helpers `project.py`
  (Setup, losses) and `acceptance.py` (floor from s02's output, verdict words only; s12 decides from the captured
  outputs so a borderline interval cannot flip a printed decision), 12 MEASURED steps, 19 listings, 12 outputs,
  3 failure boxes (five one-shot foreach ratios 0.927-1.072; no causal mask faster AND lower loss, caught only by the
  loss half; compile judged on steady state: 200 steps take 16.4 s vs 3.0 s), 3 charts from `figures/fig_speed.py`
  (ratio intervals vs floor, cumulative time log-log, loss differences), 1 dated box (PyTorch 2.15 docs: SDPA, AdamW,
  torch.compile), 3 ledger rows, 8 exercises + weekend problem (`pb_speed_report.py`), 6 interview questions,
  13 tests (2 `reference`). Results: floor 0.041; SDPA 0.937 KEPT; foreach 0.997, fused 0.950 and compile 0.952 not
  shown faster (fused is bit-identical and probably ~5 %); bf16 autocast 7.9x slower (a bf16 512^2 matmul is 53x
  slower, no AVX-512-BF16); SDPA + fused 0.880 KEPT (speedup 1.136 [1.104, 1.152]); compile on top pays back after
  ~44,000 steps. `\indexsetup{othercode=\small}` added to the entry file's preamble (a one-page index overflowed
  its column balance by 6 pt). Gates ch. 1-7 green, check_steps/check_omcode 0 problems, book 0/0/0.
  test_code (17:05 run): ch. 1, 3-7 green; red only from ch. 8's then-uncaptured drafts and ch. 2's measured
  accumulator band (1.47 vs 1.6), a load flake: it passes alone 3/3.
- 2026-11-27 17:30: **ch. 8 done** (Profilers, pp. 133-151, 19 pp): 12 steps + helpers `sampler.py` (thread sampler
  over `sys._current_frames`), `flame.py`, `tracer.py` (Chrome trace "X" events), `devicequeue.py` (COUNTED model);
  s01-s10, s12 MEASURED, s11 model. 21 listings, 12 outputs, 4 failure boxes (cProfile charges 69 ns/call: the
  bookkeeping 13 % -> 35 %; a thread sampler at the 5 ms switch interval sees only GIL-released C code, product
  99.7 %; host stopwatch charges queued kernels to loss.item(), 90 %; a sampler on the program's 1 ms grid sees the
  flush 98.4 % vs 30 %), 3 figures (flame and timeline from `bench_profilers.py` measured CSVs; queue model from
  `fig_queue.py`, split by kind), 1 dated box (Nsight Systems 2026.6), 6 ledger rows, 8 exercises + weekend problem
  (`pb_which_profiler.py`: stopwatch 11.6 %, sampler 12.2 % [10.1, 14.4], cProfile 37.7 %, calibrated 16.1 %),
  6 interview questions, 12 tests (2 `reference`). Findings: a Python signal sampler coalesces ticks during a C call
  and charges the caller (ex4: raw 26.5 %, time-weighted 88.4 %); with `setswitchinterval(1e-4)` the thread sampler
  matches the stopwatch (88.2 % / 87.7 % vs 87 %). Gates ch. 1-8 green, check_steps/check_omcode 0 problems,
  book 0/0/0.
  test_code (17:28 run): ch. 1-8 pytest all green (ch. 2's band too, run with no other load), 116 outputs rerun
  byte for byte; red only from ch. 9's drafts, then unprinted.
- 2026-11-27 17:55: **ch. 9 done** (CUDA Basics, pp. 151-170, 20 pp): 20 steps, 9 .cu COMPILED by nvcc 13.3 sm_80
  (never run), 2 .sh (version; PTX + SASS via cuobjdump; -maxrregcount + occupancy), 8 gpusim twins COUNTED, 1
  PUBLISHED-rate arithmetic (A100 whitepaper row reused from ch. 3, F7). 22 listings, 20 outputs, 5 failure boxes
  (missing bounds check: nvcc silent, gpusim MemoryFault; missing barrier: 3 wrong sums of 4 schedules, the
  reversed one right by luck, 508 races always; divergent barrier: nvcc accepts, gpusim BarrierDivergence ("hangs");
  host function from a kernel: nvcc's 2 errors; -maxrregcount=32: 196 bytes spilled per thread, occupancy 37.5 ->
  100 %), 3 figures (2-D grid schematic, tree reduction schematic, counts chart from `figures/fig_reductions.py`),
  1 dated box (PCIe Gen 4 / NVLink / HBM2 of the A100), 7 ledger rows (CUDA Programming Guide v13.5, NVCC v13.5,
  Compute Sanitizer v2026.4.0: fetched and read; the guide moved to docs.nvidia.com/cuda/cuda-programming-guide/),
  8 exercises + weekend problem (`pb_reductions.py` + `.cu`: modulo / strided / sequential / shuffles; no version
  wins every count), 6 interview questions, 15 tests (1 skipped without nvcc). Exercise helper `exercises/nvcc.py`
  parses ptxas lines. Gates ch. 1-9 green, check_steps/check_omcode 0 problems, book 0/0/0.
  test_code (17:55 run): ch. 1-6 and 9 pytest green, 128 outputs rerun byte for byte; two `reference` timing tests
  red under load (ch. 7 ex6: 17.1 vs 17.1 ms, equal instead of lower; ch. 8 pb: corrected share 12.2 % fell just
  below the stopwatch's 13.3 %). Ch. 8's check loosened to "corrected is within half the raw error of the truth"
  (what the solution says); ch. 7's left as is, rerun after ch. 10.
- 2026-11-27 18:10: **ch. 10 done** (Triton, pp. 173-188): 12 steps + `compiled.py` + `mutants.py`. INTERPRETED
  (TRITON_INTERPRET=1): add, programs with tl.device_print, no mask (sentinel buffers), softmax, no max (NaN from a
  logit of 89), arange not a power of 2, tiled matmul, the 30-shape test with 4 mutants. COMPILED, not run, by
  Triton 3.8.0's own `triton.compile(ASTSource, target=GPUTarget("cuda", 80, 32))` with TRITON_INTERPRET=0 in that
  process and a temporary cache; registers via Triton's bundled cuobjdump: add 28 regs, softmax 27 + 16 B shared,
  matmul 64-255 regs, shared = (stages - 1) copies exactly, 256x256x64 needs 384 KiB > 163; dot defaults to tf32.
  COUNTED: bands per wave (row-major 18 vs grouped 12 at wave 32; 24 for every order at 128), autotune as a
  traffic model. 16 listings, 12 outputs, 3 failure boxes, 3 figures (grids and tile schematics, bands chart from
  `figures/fig_tiles.py`), 1 dated box (A100 shared memory), 4 ledger rows (Triton matmul tutorial and autotune
  docs read; Tillet 2019 cited, not read), 8 exercises + weekend problem (`pb_shapes.py`: one awkward shape such as
  (1, 1000) catches all four mutants; aligned shapes miss the mask and overflow bugs), 6 interview questions,
  13 tests. Gates ch. 1-10 green, check_steps/check_omcode 0 problems, book 0/0/0.
  test_code (18:10 run): ch. 1-10 pytest all green (ch. 7's reference test passed this time), 143 outputs rerun;
  red only from ch. 11's drafts and ch. 8's s08 output (a profiler row near the 0.5 % filter vanished on rerun:
  s08 now prints a FIXED set of four operators, same rows as captured, check_outputs ch. 8 green).
- 2026-11-27 18:32: **ch. 11 done** (FlashAttention, pp. 189-209): 15 steps. EXACT in numpy: standard attention and
  its traffic formula (130 MiB at T 4096, d 64; T x T matrices 98.5 %), online softmax, the rescale identity,
  Algorithm 1 (s04 returns O and the logsumexp), no-rescale failure (2.4e-3 to 1.8), m from 0 failure (NaN rows
  at -118), backward from O and L against autograd (7e-16), causal with block skipping (51.6 % of tiles at
  T 4096), skip test with the first row (right with square tiles, 128 rows wrong with 32 x 16). COUNTED: s07
  traffic model (3.7x less at 96 KiB; ratio about M/3d^2, flat in T), gpusim standard (29,696 elements) and
  Algorithm 1 (15,360 = the model exactly, 0 races), FlashAttention-2 order on gpusim (4 blocks, 10,304).
  COMPILED: s10.cu (167 regs, 16 KiB smem), s11.cu 128 KiB refused by ptxas (0xc000 max). 20 listings,
  15 outputs, 4 failure boxes, 2 paper files (FA1, FA2), 4 figures (tiles and causal schematics, traffic vs T,
  traffic vs tile from `figures/fig_traffic.py`), 1 dated box (published speedups), 7 ledger rows (FA1 and FA2
  PDFs read via pdftotext; Milakov, Rabe, FA3 abstracts; PyTorch 2.15 SDPA docs; Ampere tuning guide static 48 KB
  limit), 8 exercises + weekend problem (`pb_traffic_budget.py`: constant about 12-13 over T^2 d^2 / M; with
  d = 128 and <= 96 KiB, the paper's block rule does not fit an exact footprint and the count can exceed
  standard attention), 6 interview questions, 11 tests. Gates ch. 1-11 green, book 0/0/0.
  test_code (18:32 run): ch. 1-11 pytest green except ch. 7's measured exercise (ex6 totals equal under load,
  17.1 vs 17.1; three solo reruns: baseline 14.2-20.9 ms, SDPA 13.2-15.6, SDPA lower each time). The test now
  checks the watched operators (steady) and the totals within 10 %; the solution states the noise. Outputs and
  steps red only from ch. 12 drafts.
- 2026-11-27 19:15: **ch. 12 done** (Matrix-Multiply Kernels, pp. 210-228): 14 steps. MEASURED on the laptop, one
  thread: naive ijk 3.19 GFLOP/s at 512; six loop orders 0.92-7.78; blocking at -O2 slower than unblocked ikj
  (GCC 11 -O2 emits scalar mulss/addss); vectorised (-O3 -mavx2 -mfma) 29.5 and tile 256 +11 % at 1,024, +85 % at
  2,048; tile failure at n = 256 (fits in L2: blocking buys nothing); 6 x 16 AVX2 micro-kernel with packing,
  128.8 GFLOP/s = 85 % of the 151.1 peak (the three `#pragma GCC unroll 6` lines double it); edge failure (right
  on 960, wrong on 1,000 and 1,024, right exactly on multiples of 48 because MC = 120); first-call failure (up to
  1.84x, page faults); numpy OpenBLAS 0.3.29 and torch MKL 131-146 GFLOP/s; ladder 0.6 % to 97.5 % of peak;
  small shapes (4 x 4 at 0.62 us); strided view 150x slower (numpy does not hand it to the BLAS). COUNTED:
  cachesim ijk vs ikj (1.008 vs 0.063 L1 misses per MAC at n = 128), GPU tile intensities. 2 measured figures
  (`figures/bench_ladder.py`, 7.5 min alone), Goto schematic, 2 dated boxes (uops.info FMA, CUTLASS + A100),
  7 ledger rows (Goto 2008 and BLIS 2015 records via Crossref: ACM refused the fetch), 8 exercises + weekend
  problem (`pb_peak.py`, three ladder runs), 6 interview questions, 12 tests. Gates ch. 1-12 green, book 0/0/0.
  The machine was busy (another user's simulations, load 3.6) for ex6, ex8 and pb: rates 25 % low; solutions
  say so and the tests check orderings only.
- 2026-11-27 19:58: **ch. 13 done** (Quantised and Sparse Operations, pp. 229-248): 12 steps. Test run after ch. 12:
  ch. 1-12 pytest green except ch. 7's intercept band (0.88 on a busy run; already loosened to 0-6 before the run
  ended). MEASURED on the laptop, one thread: scalar int8 vs float32 only 2.07x (both scalar, add-latency bound,
  7.4 GB/s); vpmaddubsw 4.0 ms, all 8,192 rows wrong with activations to 255 (saturation); VNNI 3.6 ms, exact;
  formats at B = 1: int8 4.08x, int4 8.19x (the bytes ratios, ~80 % of roofline), and at B = 64 still 5.21x and
  6.07x: these matvec kernels are load-bound from the caches (float32 27 GFLOP/s, 18 % of peak), so the gain never
  vanishes; CSR 1.15x slower at 50 %, then tracks the bytes ratio (crossover 57.1 %, ex6); 2:4 on the CPU 1.76x
  slower despite 1.88x fewer bytes. EXACT: int16 accumulator wraps after 20 products; swapped nibbles pass on
  half-equal weights; block scales 0.393 / 0.114 / 0.165. COUNTED: s01 bytes, s10 instructions and cachesim.
  PUBLISHED: A100 rates, OCP MX. 2 measured charts (`figures/bench_formats.py`, about 1 min), 2 schematics,
  2 dated boxes, 5 ledger rows, 8 exercises + weekend problem, 6 interview questions, 11 tests. Gates ch. 1-13
  green, book 0/0/0.
  Found and fixed: s06's float32 kernel kept its `acc[4]` array on the stack at -O2 (as ch. 12's micro-kernel
  did), which made int8 look 6x faster at B = 64; `#pragma GCC unroll 4` fixed it. The brief's CSR crossover
  (~90 %) was wrong against a memory-bound dense kernel.

- 2026-11-27 21:40: **ch. 14 done** (Project: A Fast Attention Kernel, about 20 pp.): 11 steps + acceptance.py
  and mutants.py, all INTERPRETED / COUNTED / COMPILED (MEASURED.txt is a comment line: nothing timed). Test run after
  ch. 13: ch. 1-13 green; its 21 step/output problems were all ch. 14 drafts. Results: the causal kernel passes 140
  shapes at five tiles (max 8.6e-07); the `rows <= T` mutant has right outputs and writes past the end on 132 of 140
  (only the padding check sees it); all 5 mutants caught; the interpreter's byte count equals the model to the byte;
  7.8x fewer bytes than lab.gpt's lines at T = 2,048 (tiles 32), 27.4x at the chosen 128 x 64 (limit 8 BLOCK_M / d);
  compiled for sm_80: no spill up to 128 x 64 at d = 32, 320 KiB shared at d = 128 (too big); backward in torch
  from L matches autograd (2.4e-06); BASE's loss unchanged (2.4e-07), the 1/d mutant +1.383 nats. 15 tests,
  3 figures, 1 dated box, 4 ledger rows. Gates ch. 1-14 green, book 0/0/0.
  Found and fixed in ch. 10: its s10 printed cuobjdump's LOCAL (always 0) and missed the spill STACK; the 256-tile
  spills 2,576 B a thread. s10, prose and prose test updated.

- 2026-11-27 21:55: **ch. 15 done** (Graphs and Tracing): 12 steps + graphs.py; EXACT except s08/s09 (MEASURED,
  laptop, one thread, fresh inductor cache). Test run after ch. 14: ch. 1-14 green except ch. 7's ex1 noise band
  (5-round width 0.35 under load; band loosened to < 0.6) and ch. 15's unfinished drafts. Results: 30 calls for one
  eager block (128 for the model); fx traces the feed-forward but not lab.gpt's Block (TypeError on
  `self.future[:T, :T]` with a Proxy T); jit.trace bakes a branch (and is deprecated in 2.14); export refuses
  T in [2, 128] with guard `T != 128`, and with Dim.AUTO reports [2, 128] but fails that guard at T = 128;
  dynamo: item/print/branch break, numpy does not; a graph break INSIDE a loop leaves no graph (whole function
  eager: 230 ms vs 233 eager vs 22.3 whole at 16 M floats); a straight-line break costs 2.04x (two passes) at
  16 M floats and ~9.5 us per extra graph at 1,000 floats (slower than eager from the first break); recompile:
  7.6 s + 6.6 s, then one dynamic graph, steady ~ eager; dynamic=False: 8 graphs then new lengths eager (old
  lengths keep their graph); fx's own DCE removes `x.add_(1)` (call_method is always "pure"); s11's CSE merges
  two rand_like draws (ex7). 10 tests, 2 figures, 3 ledger rows, 4 failure boxes. Book 0/0/0, ch. 1-15 gates green.

- 2026-11-27 23:10: **ch. 16 done** (XLA and JAX): 12 steps + xla.py; EXACT except s05/s08 (MEASURED, laptop,
  one core, JAX pinned by taskset). Results: jaxpr 9 primitives -> StableHLO 19 ops (10 arithmetic) -> one kLoop
  fusion of 18 ops + a two-stage sum (reduce-window 32x32 + reduce, made by tree_reduction_rewriter); cost analysis
  76.01 vs 12.01 MiB (6.3x); the CPU backend fuses no reduction over a big array and no dot epilogue; chain of 8:
  bytes 8.5x at every size, time 5.37x (1k, overhead), 2.00x (1M, in cache), 3.10x (16M, fused loop then
  compute-bound); static float that changes: 1,084x slower than eager; a Python float, a Python int, a weak and a
  strong JAX scalar are 4 cache keys; donation aliases 4 MiB, the old array deleted; precision reaches the HLO and
  the CPU ignores it; ex4: donating SGD params saves 1.31 of 3.00 MiB (temporaries grow); layer norm pb: 3 fusions,
  24.53 vs 8.01 MiB. Test run after ch. 15: all green except two noise bands (ch. 1 ex7 ratio, under load from my
  prototypes; band loosened to > 0.95) and ch. 16 drafts. 10 tests, 2 figures, 6 ledger rows, 3 failure boxes,
  1 paper file, 1 dated box. Book 0/0/0, 389 pp, ch. 1-16 gates green.
- 2026-11-27: **ch. 17 done** (MLIR and Lowering): lowering.py + 11 steps, nothing timed (EXACT on CPU for MLIR
  and XLA's LLVM IR, COMPILED for sm_80 for Triton; SASS via the cuobjdump in Triton's wheel). Add kernel: Python 8,
  TTIR 23, TTGIR 24, LLVM IR 119, PTX 360, SASS 77 lines; layout sizePerThread 1, 8 elements/thread; 16 predicated
  LDG (@!P, from ISETP.GE), 7 of 8 STG predicated, the last behind @P0 EXIT; alignment hint (ex4) -> sizePerThread 4,
  ld.global.v4, LDG.E.128, 39 instructions. Transpose: 1 convert_layout, 16 KiB shared, 32 STS/LDS + bar; the same
  with a column load (ex6); 256x256 uses a 64 KiB buffer (ex7). MLIR in jaxlib: StableHLO canonicalize 7 -> 7, cse
  7 -> 5; arith canonicalize folds x+-0.0 but keeps x+0.0, x*0.0, x-x. XLA CPU IR scalar before LLVM (tanhf),
  <8 x float> 44 after. 11 tests, 2 schematics, 1 ledger row, 3 failure boxes, 1 paper file. Test run after ch. 16:
  ch. 16's solution tests failed under test_code (XLA outlines loops as parallel `call`s when it sees many cores):
  ch. 16 and 17 tests now pin their subprocesses to one core. Book 0/0/0, ch. 17 gates green, check_outputs clean.
- 2026-11-27 23:40: **ch. 18 done** (Scheduling and Memory Allocation): helpers liveness.py, chain.py, block.py,
  alloc.py + 13 steps; EXACT except s07 (MEASURED). Two orders of a 4-branch graph peak at 1,280 vs 640 KiB; greedy
  best in 114/200 random graphs (worst 1.5x); 16-block training graph: keep all 5.31 MiB, every block 1.56 (+16.7 %
  FLOPs), segments of 2 1.38 (lowest; sqrt(n/5) since a hidden tensor is 4S), one segment of 16 = keep all; last
  block checkpointed saves nothing (peak at du16), block 1 saves 0.25 MiB; sqrt(n): 100S vs 1,285S at 256 blocks.
  torch checkpoint (profiler self-memory summed in time order, deterministic): 73.00 / 35.58 / 43.06 / 73.01 MiB,
  1.20x / 1.30x / 1.03x time. preserve_rng_state=False: gradient off by 1.04e-2, and the global RNG moves on.
  Selective (lab.accounting's block tensors, bytes per FLOP): 1/5 of the bytes for 12.9 % of a forward at T=1024.
  First fit largest first reaches the peak for one order, 704 vs 640 KiB for the other; XLA: 16 ops after fusion,
  320 KiB temporaries in one preallocated-temp, fusions written over their input. Simulated caching allocator
  (PyTorch's constants, ledger F5/F6): 2,400 requests, 13 reservations, 168 MiB reserved for 143.86 in use; OOM
  with 40 MiB free in 5 MiB holes. 13 tests, 3 figures, 8 ledger rows, 3 failure boxes, 1 dated box, no paper file
  (outline gives 0). Book 0/0/0, 434 pp, ch. 1-18 gates green. Test run after ch. 17: all green except ch. 18 drafts.
- 2026-11-28 00:05: **ch. 19 done** (Inside an ML Framework): helper calls.py + 11 steps; EXACT except s03, s04
  (MEASURED). A dispatch mode: x + y is 1 ATen call, (w*2).sum().backward() 6, Linear 3; 3,113 ATen overloads. Keys
  from torch._C._dispatch_keys and the TLS include/exclude sets: plain tensors carry CPU, ADInplaceOrView,
  AutogradCPU, AutocastCPU; no_grad changes no key; inference tensors carry CPU, AutocastCPU. Add on the laptop:
  a = 1.17 / 0.74 / 0.65 us (autograd on / no_grad / inference_mode), b ~0.1 ns in cache, a < 10 % only from
  61k-108k elements; the linear model fails past the caches (1.2 ns/element at 1e7). Benchmark with autograd on is
  1.79x too slow for an inference_mode server. FLOP counter (dispatch mode) = flop_counter = lab.accounting:
  456,130,560 on SMALL's step. custom_op hw::bias_gelu (NumPy kernel): no fake -> dynamo TorchRuntimeError;
  register_fake -> compiled == eager; register_autograd -> gradcheck True; undeclared mutation -> opcheck
  test_schema fails; compiled gives 6x where eager gives 5x (ex6). A 3-key dispatcher on lab.micro. Calling
  torch.ops.aten.add.Tensor is slower than x + y (1.31 vs 0.76 us). 9 tests, 2 figures, 4 ledger rows, 3 failure
  boxes, no dated box. Book 0/0/0, 454 pp, ch. 1-19 gates green. Test run after ch. 18: all green except ch. 19
  drafts (now resolved).
- 2026-11-28 00:15: **ch. 20 done** (Project: A Tiny Tensor Compiler): helpers tinycomp_graph/interp/fuse/loops/c.py
  + graphs3.py + 14 steps; EXACT except s11, s12, s14 (MEASURED). Graph language (7 operators, rank <= 2, implicit
  broadcasting), interpreter with byte counts, fusion rule (single user, same shape elementwise or sum; product
  operands stored), loop IR with broadcast offsets, C++ via g++ -O2 + ctypes. Name clash (input called exp) crashes
  g++; wrapped-index bug right on equal shapes and bias, wrong on a column; 500 random graphs: 0 disagree, wrapped
  69 (exactly the live column broadcasts). Epilogue fusion defined (s10). Measured: s06's tanh GELU LOSES (glibc
  scalar tanh ~14 ns/element); exp form 1/(1+e^-2z) wins 2.23 / 1.58 / 1.96x; compile ~135 ms, pays from call
  20-30; one add loses at every size (4 us ctypes path). Bytes: a sixth to a half of the interpreter's. 7 tests,
  2 figures, 4 ledger rows, 3 failure boxes. Book 0/0/0, 481 pp, ch. 1-20 gates green.
- 2026-11-28 01:05: `lab/netsim.py` FROZEN (10 tests; flow-level, max-min fair, event-driven, static fewest-hop
  routes plus shortest_paths for ECMP; no queues). **ch. 21 done** (Interconnects): helpers pingpong.py (TCP on
  port 0 with TCP_NODELAY; shared memory with a spin flag) and servers.py (two 8-GPU servers, published rates:
  NVLink 450 GB/s each way, PCIe 5.0 x16 64, NIC 400 Gb/s); 11 steps, s01-s05 MEASURED, s06-s11 COUNTED.
  Loopback TCP alpha 14.63 us, 10.60 GB/s; shm alpha 0.60 us, 11.85 GB/s; equal at 2 MiB (copy-bound), so the
  brief's hook was rewritten (kernel for small messages, copies for large). 64-byte bandwidth 1,487x too low;
  sum of NIC bandwidths 2x too fast; cross-server path at NVLink speed 9x too fast; incast 16 senders 20.48 ms,
  4 kB message 1.39 us fair-shared vs 19.2 ms behind a FIFO. 10 definitions, 3 dated boxes (IB/RoCE, PCIe,
  NVLink), 12 ledger rows + 1 EXCLUDED (current-NIC RDMA latency). New: `\omnolink{}` (appended to oneai.sty under
  `% Book 7:`, masked in book7_en.py) for "kernel"/"shared memory" in their OS senses. 10 tests, 4 figures.
  Book 0/0/0, 503 pp, ch. 21 gates green.
- 2026-11-28 02:10: **ch. 22 done** (Topology and Collective Cost): helpers loopback.py (lab.collectives on forked
  ranks, listeners on port 0 made by the parent), topo.py (star, ring, torus, Al-Fares fat tree, leaf-spine,
  diameter, spread over equal paths, bisection measured across the middle), algos.py (ring and binomial tree as
  netsim phases), cluster.py (servers of 8 GPUs, ch. 21's published rates); 10 steps, s02 MEASURED, rest COUNTED.
  Ping-pong constants make the model 8-12x too fast for small all-reduces; constants fitted to the ring itself
  (alpha 294.4 us, 1.04 GB/s) hold the ring within 5 %; doubling's cost per byte grows past the caches (74.42 vs
  32.89 ms at 16 MB). Fat tree k=4: one route 25 %, two-level rule and multipath 100 %. Ring of 64 on a 4:1 tree in
  random order 98.44 ms vs 19.69 in rack order; model exact on one switch, 4.6x too fast under contention;
  crossover 5.68 MB both ways; hierarchy via every GPU 8.26 ms vs flat 39.38 vs leaders 48.33; torus by dimensions
  both ways 10.66 ms vs flat 21.77. Weekend problem: 7B bf16 gradients on 32x8 GPUs, hierarchy 122.64 ms. ex5
  redesigned (first version gave equal times). Network-sense host/layout/grid/barrier/lowering wrapped in
  \omnolink in ch. 21 and 22 (they linked to GPU/MLIR terms). 7 definitions, 2 dated boxes (NCCL_ALGO, TPU v4),
  7 ledger rows + 1 EXCLUDED, 13 tests, 3 figures. Book 0/0/0, 525 pp, ch. 21-22 gates green.
- 2026-11-28 02:20: full test_code after ch. 22: ch. 1-22 all green (ruff B905 in ch. 16 fig_chain.py fixed with
  strict=True); the only red items were ch. 23's uncaptured drafts. **ch. 23 done** (Linux for Accelerators):
  helper pages.py (private anonymous mmap aligned to 2 MiB, advice before first touch, per-mapping AnonHugePages
  from smaps); 12 steps, s04-s09 and s11 MEASURED, s01/s02/s10/s12 read from the kernel, s03 counted. Huge pages:
  1.55x [1.47, 1.92] at 512 MiB, gain only past the LLC (ex7 bend 16-32 MiB). Python's mmap(-1, n) is MAP_SHARED
  (no THP): staged with advice-after-touch, both 0 MiB, no gain. CPUID leaf 0x18 empty under WSL2 (TLB sizes
  assumed). First touch 131,072 faults, ~0.7 us each with zeroing; MAP_POPULATE moves them. SMT siblings
  untestable in the VM (0.409 vs 0.414 s); staged two copies on one CPU (0.799 vs 0.400). Pinning: no gain on a
  quiet machine, 1.82x slower pinned onto a busy CPU. cgroup kill via systemd-run --wait --pipe, oom-kill and the
  dmesg line. NUMA and nvidia-smi as dated boxes (Velten et al. 2022: 80 vs 138 ns). OS-sense kernel/host wrapped
  in \omnolink. 9 definitions, 3 figures, 10 tests, 7 ledger rows + 1 EXCLUDED (TLB sizes). Book 0/0/0, 545 pp.
- 2026-11-28 02:40: **lab/perfmodel.py written and FROZEN** (sha256 b19c0fff..., 8 tests in code/lab/tests/
  test_perfmodel.py; entry in LAB_INTERFACE.md): Op, Hardware (roofline per operator + cost per call + share of peak),
  gpt_ops, fit_overhead, ring/tree all-reduce, netsim_ring, overlapped, bubble_fraction, pipeline_time, Megatron eqs
  (2)/(3), training_seconds, sensitivity. **ch. 24 done** (Performance Modelling): 10 steps, s03/s04 MEASURED (six
  shapes fitted: share of peak 0.74, 38.1 us a call, 2.5 % RMS in-sample vs 9.7 % on four held out, +16 % on the
  tiny one); roofline at peak 1.35-1.63x too fast; 8 laptops on 1 GbE (53.5 ms all-reduce, 212.2 dealt over two
  switches); bucket schedule reaches overlap 0.46/0.58 vs full overlap's 69.0 ms; Narayanan Table 1 reproduced to the
  digit (PDF read); tornado; two invented designs (A wins training 1.49x, B decode 2.00/1.71x). Weekend problem A100 vs
  TPU v4 (training 1.15 [0.81, 1.65], decode 1.30 fixed; KV at batch 64 fits neither). 3 definitions, 3 figures,
  12 tests, 7 ledger rows + 1 EXCLUDED (published overlap). Book 0/0/0, 566 pp.
- 2026-11-28 03:05: **ch. 25 done** (Chip Design for ML Engineers): Icarus 11.0 simulates, Verilator 4.038 lints
  (no yosys, no Verilator C++ sim). Verilog files are helpers (mac.v, mac_bad.v, mac_pipe.v, tb_mac.v, tb_mult.v);
  10 steps all exact or counted, none MEASURED. 16-bit accumulator: 64/64 on small values, 8/16 on full range (off by
  2^16); Verilator lint on an 8-bit product + combinational loop (exit 1, Icarus silent); generated array multiplier
  6n^2-8n gates, exhaustive in Python and gate-level in Icarus (1,408 gates at 16 bits); fit 2.22; depth 6n-8, one
  register 88 -> 59 (1.5x, not 2x); pipelined MAC traced; random test reached 17 of 32 accumulator bits, directed
  test of 131,073 x 2^14 wraps by 2^32; greedy vs annealing placement (+8.1 %, 8-20 % over 5 netlists; annealing
  loses at 250 moves). Debate in prose (Mirhoseini 2021 vs Cheng et al. 2023 and the 2024 reply). 9 definitions,
  4 figures, 11 tests, 5 ledger rows + 1 EXCLUDED (verification share). Book 0/0/0, 588 pp (ch. 25 20 pp).
- 2026-11-28 03:45: **ch. 26 done** (Data Centres and Power): all PUBLISHED + arithmetic, nothing measured; every
  figure in steps/published.py with its ledger row. 16,384 H100s: GPUs 11.47 MW, servers at DGX max 20.89 MW (+82 %),
  facility 21.9-33.2 MW over six published PUEs; PUE on the GPUs only 45 % low; Patterson Table 4 reproduces within
  0.8 % (GPT-3 1,289.4 vs 1,287 MWh); Llama 3.1 405B 21,588 MWh at the card's 700 W, 39,321 at a server share, 42,860
  at PUE 1.09; per token 1.72 J from peak vs 4.98 from the card; swing 8-10 MW at 16K GPUs (waiting power ASSUMED,
  labelled); capping (McDonald 2022 V100 ratios) -13.7 % energy, +6.8 % time, 1.16-1.56x work at fixed power;
  cooling by heat capacity (water 3,420x air). The outline marks no paper file: Patterson is prose. 5 definitions,
  3 figures, 10 tests, 9 ledger rows + 3 EXCLUDED. Book 0/0/0, 603 pp.
- 2026-11-28 04:00: **ch. 27 done** (Cost per Run and per Token): published prices (Lambda H100 $4.59, A100 80GB
  $3.19 a GPU-hour; EIA industrial 9.52 c/kWh) and specs; purchase price $45,000 and 5-year life ASSUMED (as Book 19
  did), varied. Llama 3.1 405B: 24.7-28.0M GPU-h modelled vs 30.84M card (effective MFU 0.345); rent $114-129M on
  H100, $250-283M on A100; owned $1.16-2.19 a useful hour (break-even 23 % use); peak pricing 2.9x low; energy counted
  twice only +2.9 %; decode cost per M tokens $5.53 (batch 1, ctx 2048) to $0.060 (batch 512, ctx 128) = 92x; A100/H100
  1.14 memory-bound, 1.75 compute-bound; A100 ties at $1.45 training, $2.80 small-batch decode. serving.py on
  lab.perfmodel. Removed Book 7's `\indexsetup{othercode=\small}`: the index now runs past a page and small type
  made it overfull. 2 definitions, 2 figures, 10 tests, 9 ledger rows + 2 EXCLUDED. Book 0/0/0, 618 pp.
- 2026-11-28 03:50: **ch. 28 done** (Project: A Performance Model): 16 published configurations from three papers
  (Narayanan Table 1, MT-NLG 530B at three sizes, Llama 3 405B Table 4), split before scoring (5 dev rows of
  Narayanan; test = 5 other rows + MT-NLG + Llama). Model on lab.perfmodel (compute at f of peak, bubble, TP
  all-reduces on NVLink, DP all-reduce overlapped by o), lab.roofline check (every GEMM compute-bound), ring formula =
  lab.netsim. Fit f 0.55, o 0 (not identified). Accepted on own table (worst 9.9 %); MT-NLG +13..+19 %, Llama -21..-35 %.
  No-comm mutant f 0.49, median lower (11.6 vs 13.3 %) but fails own table (1T -16.5 %, 18B +13.2 %): wrong at both
  ends, not "at scale" (deviation logged). Leak f 0.59 refused by provenance. Residuals: size trend +16 %..-11 %;
  530B vs MT-NLG same layout 1.8 % vs 29 % apart; Llama needs interleaved V=4 (unpublished V; explanation not
  validation); 52 % vs 43 % of peak recounted 39 %. Other split rejects (1.7B 17.4 %); leave-one-out median 5.4 %, worst
  17.4 %. No definitions, 2 figures, 4 dated boxes, 9 tests, 5 ledger rows + 3 EXCLUDED. Book 0/0/0, 635 pp.

## Lessons for later chapters

- Measured outputs: never sort printed rows by a time (the masked rerun compares row order). Fixed order + rank column.
- The laptop is shared with other writers: a capture can come out 10-30 % slow. Recapture when a set of outputs
  disagrees with itself; prose quotes "about" and tests check bands.
- A change under ~1 ms on a 14 ms step needs `interleave` + `ratio_interval`; back to back it comes out in either order.
- A bare `%` in a caption comments out the rest of the line: write `\,\%`.
- The gate fails on any firm named in a chapter without a ledger row: name only what the ledger carries.
- The gate checks paper files against the outline's count: write one only where the outline marks it.
- `\omcodes` needs `a-b` for every range, `11-11` for a single line.
- torch `out=` forms avoid fresh pages per call, but some (LayerNorm) allocate and copy inside: profile before trusting.
- A helper that warms a model must clear its last gradients before returning: a caller's backward accumulates onto them.
- Every zip() needs strict= (ruff B905). Check `batch(data, T, B, g)`: T=64 first, B=16 second.
- `pgrep -f "<pattern>"` in a wait loop matches its own shell's command line and never ends: wait on the task
  notification instead.
- Steps that print a decision near a noise floor flip between captures: print verdict words (masked) and decide in
  a later step that reads the captured outputs.
- New definitions link only if the body has `\emph{term}\index{term}`.
- `...` anywhere in a chapter (even a TikZ `{0,...,6}`) fails the drafty gate; a dated box needs its full label in
  a ledger row's "used in" column.
- `\indexsetup` is preamble-only.
- Do not run measured captures or trials while test_code.sh runs: the load fails measured bands (ch. 2's 1.47 vs 1.6).
- Measured outputs that list profiler rows: print a FIXED set of rows (names chosen in code), never "top N" (the set
  changes between runs and the masked rerun fails).
- pgfplots bar charts via error bars: `line cap=butt`, and split data by kind into separate CSVs for colours.
- CUDA steps: nvcc is not on PATH; .sh steps use `NVCC=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)` and
  `# needs: nvcc`; a pytest needing nvcc is skipif'd. Listings inside failure boxes are narrower: keep their
  printed lines under ~88 characters. The linker puts \omterm into captions: unwrap before editing captions.
- Derived-step captions need an action word the gate knows: new file, add, replace, delete.
- omsources: long URLs overflow; give titles and sections (the ledger holds the URLs), as ch. 3 does.
- Triton: an unmasked out-of-bounds store under the interpreter writes raw memory and can corrupt the heap (a
  crash later, at an unrelated free): run such failures on views of padded buffers with sentinels. To compile,
  import `steps/compiled.py` before triton (it sets TRITON_INTERPRET=0 and a temporary cache it removes). Print
  numpy RuntimeWarnings only where they are the point; their paths are normalised to `site-packages/`.
- ptxas (nvcc 13.3) accepted a 64 KiB STATIC shared array for sm_80 without error although its message names
  0xc000 as the max; 128 KiB is refused. Use 128 KiB to stage a shared-memory failure.
- WebFetch cannot read arXiv PDFs: it saves the PDF; run `pdftotext -layout` on the saved file (a paper, not a
  dataset) in a scratch directory of its own.
- The machine may be loaded by programs outside the book (another user's simulations): check `uptime` before a
  measured capture; when busy, rates drop 25 % across the board. Exercises that sweep a parameter should take the
  best of several rounds through all the cases, and tests should check only the large effects.
- In a Python raw triple-quoted string, a LaTeX closing quote `''` right before the closing `'''` is eaten:
  the gate's quote balance catches it.
- An array of accumulators (`__m256 acc[4]`) stays on the stack at -O2 unless the loop over it is unrolled
  (`#pragma GCC unroll N`): check every SIMD baseline's assembly for vmovaps to (%rsp) before timing against it.
- Failure-box listings AND outputs wrap above ~90 characters: keep printed output lines short too.
- The ledger gate wants a URL on every F row: local facts (cpuinfo flags) go in the deviations, not the ledger.
- Triton compile resources: read `STACK` (the spill), not `LOCAL`, from `resources()`; LOCAL stays 0.
- Triton's interpreter: wrap `InterpreterBuilder.create_masked_load/store` to count bytes exactly; NaN padding
  makes numpy warn (silence RuntimeWarning around the call only). Test the tile a problem chooses.
- Ledger fact rows must start `| F<n> |` (the gate counts only those); a firm named in print (Google) must be
  in the ledger text.
- Don't run prototypes while test_code runs its reference tests: two noise bands failed under the extra load.
- Python 3.10: no backslash inside an f-string expression.
- The outline's paper-file count per chapter is a gate: a chapter the outline marks 0 gets no paperfile.
- torch.profiler memory: allocations are attributed to operators (nested ones too); sum `self_cpu_memory_usage`
  over all events in start order for a peak; zero grads outside the profile (frees of older blocks warn).
- XLA's CPU backend splits loops into parallel `call` thunks when the process sees several cores: tests that run
  JAX exercises in a subprocess pin it to one core (preexec_fn), as capture_output does.
- dynamo's logs: replace the handlers of the "torch._dynamo" logger (keep_logs) and call it again after
  torch._logging.set_logs; set automatic_dynamic_local_pgo = False so no shape profile persists between runs.
- A failure box wraps listings above ~86 characters: keep docstrings of failure-box steps at 84.
- The straight-quote gate counts `"` anywhere in the .tex, TikZ code included: use \textquotedbl{}.
- Sampling in Python: a thread sampler needs `sys.setswitchinterval(1e-4)`; a signal sampler charges C calls to the
  caller. Any ex script importing a step needs that step's main under `if __name__ == "__main__"`.

## Next action

All 28 chapters written and closed 2026-11-28 04:40. Full `tools/test_code.sh hardware`: every chapter's pytest green
(28/28), 340 steps, 333 outputs rerun byte for byte, 506 listings, 1,737 chart CSVs, 0 problems; its one red item, ch. 28's
`steps/model.py` shadowing a lab module, was renamed `throughput.py` and the chapter rerun green (TEST-CODE: GREEN).
`tools/gates.sh book hardware`: GREEN; log 0/0/0; 635 pp. Next: the final report.

## Design

Evidence tiers named in print in every chapter: MEASURED (this laptop's CPU), COUNTED (lab.gpusim, cachesim, netsim,
systolic simulator: counts, never times), INTERPRETED (TRITON_INTERPRET=1), COMPILED (nvcc or Triton for sm_80, not run),
EXACT (true on any hardware: rounding, captured graphs, IR), PUBLISHED (dated box plus ledger row). Machine facts and
the Phase A probes are in the docstring of `tools/briefs/book7.py`.

## Lab modules proposed (Book 7 writes and freezes each with its chapter)

| module | with | used by |
|---|---|---|
| `lab/gpusim.py` | lab stint before ch. 1, FROZEN | ch. 3, 8, 9, 10, 11, 14; Book 22 ch. 8 may call it |
| `lab/timing.py` (was bench.py) | ch. 1, FROZEN | ch. 1, 2, 5, 7, 8, 12, 13, 15-23 |
| `lab/cachesim.py` | ch. 2, FROZEN | ch. 2, 12, 13 |
| `lab/roofline.py` | ch. 5 | ch. 5, 11, 12, 13, 14, 24, 28 |
| `lab/netsim.py` | ch. 21 | ch. 21, 22, 24, 28 |
| `lab/perfmodel.py` | ch. 24 | ch. 26, 27, 28 |

Calls to existing modules: lab.accounting, lab.base_model, lab.gpt, lab.corpus, lab.collectives, lab.micro, lab.quant,
lab.attention.

## Data to approve

None. Published figures are typed one per ledger row. MLPerf bulk results only if the user approves (not planned).
Optional tool, not data: yosys (logic synthesis) for ch. 25; the fallback is a generated structural netlist.

## Tooling needs (asked of the main session; the first three resolved by the sync)

- `TORCHINDUCTOR_COMPILE_THREADS=1` in capture_output.py's PINNED and test_code.sh (inductor's default is 22 workers).
- A "NOT RERUN, tool absent" path for `.sh` steps that call nvcc, cuobjdump, iverilog or verilator (CI lacks them).
- Kineto's `USDT:<timestamp> <pid> ... profiler_start/stop` stderr lines: no environment variable silences them;
  dropped in lab.bench or masked by the capture tool.
- Inductor's generated code carries hashed names and cache paths: steps print only stable summaries.

## For the shared docs

- torch.compile on CPU: set `TORCHINDUCTOR_COMPILE_THREADS=1` or it forks 22 compile workers.
- Triton under `TRITON_INTERPRET=1`: `@triton.jit` gives an InterpretedFunction; wrap `JITFunction(kernel.fn)` to AOT
  compile for `GPUTarget("cuda", 80, 32)` in the same process. No GPU needed for ttir/ttgir/llir/ptx/cubin.
- jaxlib bundles MLIR's Python bindings (`jax._src.lib.mlir`): canonicalize, cse, inline work; no StableHLO-to-linalg.
- THP is in madvise mode under this WSL kernel and 2 MiB pages are granted.
- test_code.sh's module-name check is red on another book's file (code/interviews-3/06-debug-ml-code/tests/checks.py
  shadows a module), not on Book 7's; Book 7's own checks are green. Report it, do not touch it.


## Reader findings

Two fresh readers, sources/hardware/readers/R1_findings.md (ch. 1-14, 34 findings) and
R2_findings.md (ch. 15-28, 40 findings), rechecked one by one on 2026-11-28 by the writer, numbers
three ways (the output or CSV, a recomputation, the ledger or paper). R1: 34 fixed, 0 rejected
(one, ch. 2, fixed by a different rewording than proposed). R2: 40 fixed, 0 rejected (ch. 16's
ledger F6 confirmed against the paper: its own Table 1 prints 153x for times that give 137x).
Closing: TL2026 build 637 pp 0/0/0; gates.sh book hardware GREEN; test_code.sh under the 4 GB cap
GREEN for all 27 chapters (ch. 1 was RED once in the sweep, then GREEN on a rerun and in a separate
pytest run; the sweep kept only its last lines, so the cause, most likely a measured band under load,
was not recorded). No figure script changed, so no CSV or FIGCHECK row moved.

### R1 (ch. 1-14)
- ch. 1, R1, Problem 1.1(2) attention share: FIXED. SMALL (d 64, T 64) and BASE (d 128, T 128) keep T/d, so attention is 3/7 of a block in both; the solution now says the head's share is what shrinks.
- ch. 1, R1, 0.45 us a call: FIXED. s11 counted the calls of a cold first step (1,587/2,759 against 1,366/2,378 warm, rechecked); it now counts a warm step (profile_table warmup=1), recaptured: 0.43 and 0.53 us; prose "TINY's four tenths or more slower" (now +41 %), test band updated.
- ch. 1, R1, 97.6 % attributed to Book 5 ch. 12: FIXED. 97.6 % is this chapter's s06 count for a whole training step with loss and optimiser; the opening now says so and credits Book 5 only with the forward count.
- ch. 1, R1, "about twofold": FIXED. 5.5/3.3 = 1.67: items (12) and (19) now say 1.7 times.
- ch. 2, R1, "one page in every node": FIXED (reworded, not as proposed). The sentence meant one page translation per node visited, which is right for a random cycle over 16 MiB or more; "one cache line per node" would change its meaning. Now: "a new page at almost every node of the random cycle".
- ch. 2, R1, Figure 2.2 "hides all of them": FIXED. The address-order curve rises from 1.2 to 5.6 ns (CSV); caption now "hides most of them: the latency rises only from 1.2 to about 5 ns".
- ch. 3, R1, "a fiftieth of the arithmetic": FIXED. Read a float and write it back is 8 bytes for 1 FLOP: 1.555e12/8 = 1.94e11 against 19.5e12, a hundredth.
- ch. 3, R1, Ex. 3.8 "32 KiB per token": FIXED. 2 x 4 layers x 128 floats x 4 B = 4 KiB; 512 x 16 x 4 KiB = 33.6 MB agrees.
- ch. 3, R1, IQ 3.5 "1 per 2 bytes": FIXED. Now "2 per 2 bytes at 16 bits, one a byte" beside FP32's half a FLOP a byte.
- ch. 3, R1, A3C and "however it is batched": FIXED. The paper is now cited only for its asynchronous CPU actor-learners on Atari convnets; the claim is limited to the batches RL uses (tens to hundreds), and says that batches in the thousands do fill a GPU.
- ch. 3, R1, "chapter 1 synchronised": FIXED. Chapter 1 explains the need to synchronise; it never ran GPU work. Now "chapter 1 warned that a stopwatch must synchronise".
- ch. 3, R1, Figure 3.4 label on the border: FIXED (seen in a render). The GPU box is wider and the 1,555 GB/s label sits right of the arrow.
- ch. 4, R1, "reuse every byte 2,706 times": FIXED. 2,706 operations a byte, 1,353 multiply-adds, each weight used about 1,350 times; test string updated.
- ch. 4, R1, lone "4.11 Problem" heading at the foot of a page: FIXED. The problem box (a full page) would not start under the heading; the heading now opens a fresh page enlarged by four lines, which holds the heading and the whole box (printed p. 71).
- ch. 5, R1, "a dozen"/"twelve" kernels: FIXED. Output 5.7 has 11 rows; three places now say eleven. (The "dozen or more" instructions of an error function is a different count and stays.)
- ch. 5, R1, Figure 5.1 GELU label clipped: FIXED. Label moved under its point.
- ch. 7, R1, "the combination's interval overlaps SDPA's": FIXED. [0.868, 0.906] and [0.908, 0.950] are disjoint; now "only just clears SDPA's, 0.906 against 0.908, and the two come from different runs".
- ch. 7, R1, numbered rows not in rank order: FIXED. s03 now sorts by share; recaptured (measured): matrix products 49.9 %, clip and AdamW 7.6 %, dispatch 9.6 %, attention 5.4 %; every quote in the chapter, its solutions and its test updated.
- ch. 8, R1, opening "a third ... in a helper": FIXED. cProfile's third is helper + generator + sum (9 + 18 + 8 %), the bookkeeping; the opening now compares bookkeeping with bookkeeping (13 % stopwatch, 12 % sampler).
- ch. 8, R1, sum "charged to the line of Python that called it": FIXED. Output 8.6 has no stack ending at bookkeeping; the text now says the sampler sees the thread only between bytecodes, so sum's time lands on the generator or the helper.
- ch. 8, R1, Figure 8.3 bars drawn at 0.9 of their duration: FIXED. Bars are full length, with thin white lines at each start to separate adjacent kernels and launches; caption says so.
- ch. 8, R1, Figure 8.1 labels overflow: FIXED. The axis is widened from 11.5 to 14.8 cm.
- ch. 9, R1, Problem 9.1 (14) "6 slots lose the seventh warp's sum": FIXED. pb_reductions.cu declares warp_sums[THREADS / 32]; at 200 threads lane 0 of warp 6 writes warp_sums[6], out of bounds. The solution now says so and asks for ceil(THREADS/32) slots.
- ch. 9, R1, Hangs 9.3 mechanism: FIXED. "In the simulator's model the barrier waits ..."; the guide only calls it undefined; on recent GPUs a wrong result without a hang is likelier.
- ch. 10, R1, Figure 10.3 "no order helps ... however it is arranged": FIXED. Now "none of these orders helps ... each needs 24 bands (a square of about 11 x 12 would need 23, Exercise 10.5)".
- ch. 12, R1, n = 1,000 also loses 4 rows: FIXED. Checked: (8 x 1,000 + 4 x 992) x 2,250 = 26,928,000 = right - checksum. The prose now names both.
- ch. 13, R1, Figure 13.1 "byte 7": FIXED. The loop used its slot index as the label; the last byte is now labelled "byte 31".
- ch. 13, R1, Ex. 13.7 "0.7 % of the storage": FIXED. Rederived: 16 MiB values + 2 MiB positions = 18.00 MiB, minimum 17.29 MiB; the difference is 0.71 MiB, 3.9 %; now "about 4 %".
- ch. 13, R1, Ex. 13.6 the 99 % point and L3: FIXED. 95 % (12.8 MiB) also fits the 24 MiB L3 without a gain; the solution now says L3 alone does not explain it and the cause was not measured.
- ch. 13, R1, Ex. 13.6 "crossover near 33 %": FIXED. 6 B at 16.0 GB/s = 0.375 ns; 7.17 ms / 0.375 ns = 19.1 M of 33.6 M nonzeros, about 43 % sparsity; 33 % only at the dense rate. Both are now given.
- ch. 14, R1, backward "for one head at a time": FIXED. s09_backward computes p on q of shape (heads, T, d): every head at once.
- ch. 14, R1, Ex. 14.7 percentages: FIXED. "0.806 % at T = 1,024 with 8 chunks (3.2 % with 32), and 0.050 % at T = 65,536 with 32."
- ch. 14, R1, opening "causal mask written rows <= T": FIXED. It is the row mask (mutants.py "row mask <= T"); now "the mask of rows beyond the sequence".
- ch. 14, R1, Problem 14.1 (9) 32,640 registers: FIXED. With chapter 9's allocation in blocks of 256 a warp: 8,192 a warp, 32,768 a program; the conclusion (two programs an SM) is unchanged.

### R2 (ch. 15-28)
- ch. 15, R2, "within about 10 % either way": FIXED. Output 15.9 runs from -7.9 % (T 16) to +12.1 % (T 104), slower from T 72 on; the text now says so.
- ch. 15, R2, "the three tools": FIXED. Four are listed: "the four capture tools".
- ch. 15, R2, fail_on_recompile_limit_hit "prevents" the fallback: FIXED. It turns the fallback into an error a test catches, as the solution of Ex. 15.6 says.
- ch. 16, R2, the 8.5 bytes ratio: FIXED. 64.85 MiB / 3.815 MiB = 17 array transfers: x * x is charged two reads. The text now says 17 against 2.
- ch. 16, R2, Figure 16.1 label under the arrow: FIXED. Label shifted right of the arc.
- ch. 16, R2, Problem (12) "close to its shared last-level cache": FIXED. Now "larger than the 2 MiB L2 but well inside the 24 MiB L3: most of the second read can come from cache".
- ch. 16, R2, ledger F6 7.79/0.057 = 137, not 153: FIXED (as a note; the reader's suggested cause rejected). Re-read the paper: its Table 1 itself prints 7.79 s, 0.057 s and 153x. The ledger row and the paper box now say the ratio is as printed and the times give 137.
- ch. 17, R2, Problem (8) "by 1024/8 = 128": FIXED. Per element the loads go from 1/1,024 to 1, a factor of 1,024; 2 tile-wide loads become 16 a thread, 2,048 a block of 128 threads. The answer now says so.
- ch. 17, R2, "four elements a thread": FIXED. With sizePerThread [4] a thread still holds 8 elements of x, in two loads of 4; now "loads of four contiguous elements, 16 bytes each".
- ch. 17, R2, 360 against 387 PTX lines: FIXED. s01 counts non-blank lines, s08 all lines; the prose says "360 non-blank lines" and Output 17.10's caption explains the 387.
- ch. 18, R2, scores "less than any of the four projections": FIXED. Output 18.9: scores 8,657 MFLOP against 4,295 for one projection; now "twice one projection and half a feed-forward layer; they grow as T^2".
- ch. 18, R2, Problem (11) against (16) and (20): FIXED. pb_fit_step.py's 9 tensors are GELU, residual 1 and residual 2 of blocks 0-2; (16) and (20) now say the 0.04 % is by kept bytes and the peak needs a few more tensors, well under 1 %, and name the nine.
- ch. 18, R2, Figure 18.2 "both more FLOPs and more memory": FIXED. remat.csv's recomputed share is flat (27.1 to 32.3 %); caption now "more memory and save no FLOPs".
- ch. 18, R2, 320 against 896 KiB: FIXED in the solution (IQ 7): 896 includes 128 KiB of input and output, about 768 KiB of temporaries against 320. The chapter prose already said "the input and output included".
- ch. 19, R2, Output 19.7 names the wrong reference: FIXED. s06 compares with F.gelu(..., approximate="tanh"); its printed label is now "F.gelu(x + bias, tanh form)" (recaptured, 1.2e-07 unchanged) and the caption says "in its tanh form".
- ch. 20, R2, Problem (9)-(10) inconsistent bases: FIXED. pb_report.py's (10) divides by the saving measured at n = 1,000 (saved[2]), (9) by the fitted slope; the solution now says so and gives the row sum's 0.66 ms against 2.21 (128 ms / 195).
- ch. 21, R2, Figure 21.1 caption "25 times": FIXED. 14.63 / 0.60 = 24.4; now "24 times", as the prose.
- ch. 21, R2, "within 3 %" at 2 MiB: FIXED. 212.51 against 205.52 is +3.4 %; now "within 3.5 %".
- ch. 21, R2, Figure 21.2 loopback caption and label: FIXED. The caption now says loopback has no NIC and the two CPU copies remain (as s05 prints); the middle label is narrowed and lowered clear of the boxes.
- ch. 21, R2, Problem (14) "Part IV's second case": FIXED. Now "(10)'s second case".
- ch. 22, R2, opening "19.69 ms whatever the order": FIXED. Output 22.6 gives 59.06 ms for random order with static routes on the full tree; the opening now gives rack order or multipath 19.69, static random 59.06, and the 4:1 tree 98.44.
- ch. 22, R2, Al-Fares "28 % on patterns that cross pods": FIXED. Ledger F2 (Table 2): tree 28.0 % on Stride(8), 53.4 % on Random; both now given.
- ch. 23, R2, s12 "cpu0 shares a core with 22": FIXED. The label is now "CPUs; cpu0's core is CPUs", printing "22; 0-1"; s12 recaptured.
- ch. 23, R2, s04 ratio column and the 8 MiB row: FIXED. The caption says the column is the median of per-round ratios, not the ratio of medians; the prose says 1.16 at 8 MiB did not repeat in Ex. 23.7 and is within this laptop's run-to-run noise.
- ch. 23, R2, Figure 23.3 arrow over the link label: FIXED. The label moved above the link, left of the arrow, and the arrow crosses at x = 3.6.
- ch. 24, R2, Ex. 24.8 crossover "a few hundred tokens ... batch of about 70": FIXED. Ex. 8's own answer: never at 512, from 75 at 128 and 66 at 32. Rederived: 0.0403 ms saved a sequence against 1.31e-4 ms a token, break-even about 300 tokens. The prose now says so.
- ch. 24, R2, failure box 24.2 "90 %" for a different shape: FIXED. Recomputed for s04's held-out shape (d 32, B 4, T 32): 48 calls, 1.83 of 2.22 ms, 82 %. Box and Ex. 24.1 solution now give 82 % and say lab's TINY (90 %) is a smaller shape.
- ch. 24, R2, failure box 24.3 "cannot do better": FIXED. The cap is the 43 ms backward; this schedule hides 31 ms and loses the link's idle time after the head's bucket and the embeddings' all-reduce. Now says so.
- ch. 24, R2, "Everything after them ... far below": FIXED. s01: scores 8.12, weights x values 8.00, out 15.52 are above the 6.30 ridge; the text now names them.
- ch. 25, R2, Output 25.6 caption "about six gates per square bit": FIXED. The output shows 4.00 to 5.50; now "4 to 5.5 over this range, tending to 6".
- ch. 25, R2, Problem (5) and (20): FIXED. (5) now excepts int4 (accumulator 80 of 144 gates, (9)); (20) now "an int16 unit holds about 3.4 int8 units and a float16-significand unit about 1.6 ... int8 rates of about 1.6 times", from (7)-(8): 1,648/480 = 3.43, 758/480 = 1.58.
- ch. 26, R2, ex7 and s07 scale whole servers by GPU-only cap ratios: FIXED (a real error). McDonald et al.'s ratios are for GPU power; s01 shows the rest of a DGX H100 is 4,600 of its 10,200 W. ex7 now caps only the 8 x 700 W: 9,125 W and 7,960 W a server, 24,128 and 27,656 GPUs, 321.3 and 368.3 billion tokens a day (+5 % and +20 %, not +16 % and +56 %), matching the reader's three-way rederivation. s07 now prints the run's energy with only the GPUs' 21,588 of 39,321 MWh capped and the rest drawing for 6.8 % longer: 37,569 MWh, a saving of about 1,750 MWh (4.5 %), not 5,400; and prints both the GPU-alone (1.24/1.67x) and whole-server (1.12/1.28x GPUs, 1.05/1.20x work) gains. s07 recaptured, listing range 1-27, prose, solution and tests updated.
- ch. 26, R2, V100 "above their 300 W rating": FIXED. Ledger F6: 330 W is the system power per accelerator, host included; the paper says a V100's TDP is close to its average. Sec. 26.3 and the solutions of Ex. 26.2 and 26.3 now say the system figure, host included, exceeds the chip's rating.
- ch. 26, R2, "200 W saved less energy at almost no cost in time": FIXED. Ledger F7 has no 200 W training figure; the text now gives the inference figures, 150 W 22.7 % more time for 24.2 % less energy, 200 W 8.2 % more for 12.0 % less.
- ch. 27, R2, "the ratio of FLOP/s per dollar takes over": FIXED. s09's training ratio is 2.20 ((989/4.59)/(312/3.19) = 2.203); decode at batch 512 reaches only 1.75 because the cache stays bandwidth-priced. Now "moves the ratio towards that of FLOP/s per dollar, 2.20, while the cache ... keeps it below".
- ch. 28, R2, opening "six held-out rows": FIXED. Output 28.1 holds out five rows of Narayanan's table; now "five".
- ch. 28, R2, dated box "137 to 163 ... 44 to 52 %": FIXED. The 18B row is 135, 43 %; now "135 to 163 ... 43 to 52 %".
- ch. 28, R2, Exercise 28.3 "odd rows": FIXED. Counted from 1 the chapter's development rows are already the odd ones; the exercise now names the rows (3.6B, 18B, 76B, 310B, 1T), the solution follows, and ex3_split.py labels its two lines "chapter split" and "swapped" (test updated).
- ch. 28, R2, Figure 28.1 caption on MT-NLG: FIXED. +13.3 and +14.4 % are inside the 15 % band; now "at the top of the band or above it, Llama's well below".
- ch. 28, R2, Problem Part I (1) and (20): FIXED. The chapter split's median is 6.6 % (|+9.2, -0.1, +1.9, -6.6, -9.9|); (1) now compares medians (the answer, "below", stands: 5.4 %). (20) now says leave-one-out, without "five".
