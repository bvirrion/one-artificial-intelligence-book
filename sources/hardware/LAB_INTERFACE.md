# Book 7 lab interfaces (append-only; a FROZEN module is never edited, its owner included)

Written by Book 7's writer. A module under a FROZEN heading stays byte-identical from then on (its sha256 is given);
additions go in a new module, and a defect goes to the main session. Every count here is a count, never a time: no
GPU runs in this series, and nothing in these modules measures or implies a GPU speed.

## FROZEN 2026-11-27 12:58: lab/gpusim.py

sha256 c536f068653abe7f06e70d0417f35c0d40ee8139118bb25483ab53793ee86648

Tests: `code/lab/tests/test_gpusim.py` (30 tests, under a second; numpy only, no torch). The module docstring says what
is modelled and what is not; read it before quoting a count.

```python
GPUSpec(name="SIM", warp_size=32, sector_bytes=32, line_bytes=128, banks=32, bank_bytes=4, max_threads_per_block=1024,
        max_block_dims=(1024, 1024, 64), max_grid_dims=(2**31-1, 65535, 65535), max_shared_per_block=48*1024,
        alignment=256)            # frozen dataclass; SIM = GPUSpec(), a teaching model, not a real GPU
CC80                              # dict of compute capability 8.0 limits (CUDA guide + Ampere tuning guide; register
                                  # unit 256 and shared unit 128 are the Occupancy Calculator's): max_blocks_per_sm 32,
                                  # max_warps_per_sm 64, max_threads_per_sm 2048, registers_per_sm 65536,
                                  # max_registers_per_thread 255, shared_per_sm 167936, max_shared_per_block 49152,
                                  # max_shared_per_block_optin 166912, shared_reserved_per_block 1024, ...
Dim3(x, y, z)                     # namedtuple
Device(spec=SIM)
    .array(host, name=None) -> DeviceArray        # copy host -> device; counts h2d_bytes
    .empty(shape, dtype=float32, name=None)       # poisoned: NaN for floats, iinfo.min for integers
    .zeros(shape, dtype=float32, name=None)
    .to_host(arr) -> np.ndarray                   # copy device -> host; counts d2h_bytes
    .launch(kernel, grid, block, *args, schedule="ordered"|"reversed"|<int seed>, races=True,
            instructions=True) -> Counters        # grid, block: int or tuple of up to 3
    .counters                                     # Counters summed over every launch and transfer
DeviceArray: .name .shape .dtype .size .nbytes .itemsize .space ("global" or "shared") .base (byte address)
    a[i], a[i, j] = v                             # one element per access, integer indices; touching it from the
                                                  # host outside a launch is a MemoryFault
kernel(t, *args)                                  # a plain function, or a generator when it synchronises
    t.threadIdx t.blockIdx t.blockDim t.gridDim   # Dim3
    t.lane t.warp t.warp_size                     # lane in its warp, warp index in its block
    t.shared(name, shape, dtype=float32)          # the block's shared array (same object for all its threads)
    t.atomic_add(arr, index, value) -> old        # never a race; counts atomics
    yield t.syncthreads()                         # __syncthreads()
    yield t.syncwarp()                            # __syncwarp()
    v = yield t.shfl_down(v, delta)               # __shfl_down_sync over the full warp; out of range keeps own v
    v = yield t.shfl_xor(v, mask)                 # __shfl_xor_sync
Counters fields (ints): launches blocks threads warps warp_instructions thread_instructions
    global_load_requests global_load_sectors global_load_lines global_load_bytes
    global_store_requests global_store_sectors global_store_lines global_store_bytes
    shared_load_requests shared_store_requests shared_wavefronts bank_conflicts
    barriers warp_syncs shuffles atomics races h2d_bytes d2h_bytes
  properties: simt_efficiency global_bytes_moved global_bytes_requested global_efficiency
  .race_examples (first five, in words)  .as_dict()  .report(fields=None)  c1 + c2
occupancy(limits, threads_per_block, registers_per_thread, shared_bytes_per_block)
    -> {"blocks_per_sm", "warps_per_sm", "occupancy", "limiter", "by": {limit: blocks}}
coalescing(addresses, size=4, sector_bytes=32) -> {"sectors", "bytes_requested", "bytes_moved", "efficiency"}
MemoryFault, BarrierDivergence, LaunchError       # exceptions
```

Rules a caller must know:

- A warp request is the k-th access of each lane on one source line. A global request moves every 32-byte sector it
  touches. There is no cache, so a sector read twice is moved twice: the counts are DRAM traffic with no reuse.
- An instruction is a source line of the kernel's own file. Keep helper functions in that file, or their lines go
  uncounted. Lines of numpy or of the caller are never counted.
- Code between two yields runs one thread at a time, in the order `schedule` gives. A result that changes with the
  schedule is a race. The detector reports conflicting accesses that no barrier of the block, and no syncwarp of the
  warp, separates.
- Speed: about 50,000 simple threads a second on one core. Keep grids small (T = 64, d = 16 for attention).

Example (Book 7 ch. 3 and 9; Books 21 ch. 12 and 22 ch. 8 may call it the same way):

```python
import numpy as np
from lab.gpusim import Device
dev = Device()
x, y = dev.array(np.arange(256, dtype=np.float32)), dev.empty(256)
def double(t, x, y, n):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i < n:
        y[i] = 2 * x[i]
c = dev.launch(double, 4, 64, x, y, 256)
c.global_load_sectors, c.global_efficiency      # (32, 1.0): 8 warp requests of 4 sectors each
```

## FROZEN 2026-11-27 13:34: lab/timing.py

sha256 9871469a3f15fc0a0eab446d8170d57b08047ce6b931d423c0cc252baf53f0f7

Tests: `code/lab/tests/test_timing.py` (6 tests on a fake clock, plus one profile of a matrix product). The sync named
it `lab/timing.py` in place of the proposed `lab/bench.py`. Wall-clock seconds on the host only: it never synchronises
a device, and nothing timed with it is a GPU time.

```python
Timing(times, first=None)          # dataclass: .n .median .q10 .q90 (linear interpolation, numpy's rule) .mean .min
                                   # .ms(digits=1) -> "median ms [q10, q90]"; .first: the very first call, alone
measure(fn, repeat=30, warmup=5, timer=time.perf_counter) -> Timing
                                   # warmup untimed calls (the first timed alone as .first), then repeat timed calls
interleave({name: fn}, rounds=7, repeat=5, warmup=3, timer=...) -> {name: Timing of per-round medians}
                                   # rounds run a b a b ...: a drift of the machine hits every side
ratio_interval(a, b, level=0.95, n_boot=2000, seed=0) -> (median of b/a over paired rounds, low, high)
                                   # bootstrap over rounds; ValueError unless a.n == b.n > 0
quiet_stderr()                     # context manager: file descriptor 2 to a temporary file (C++ libraries' lines)
profile_table(fn, steps=3, warmup=1, profile_memory=False, record_shapes=False) -> [dict]
                                   # torch.profiler, CPU only: {"name", "calls", "self_s", "total_s"[, "self_bytes"]}
                                   # summed over `steps` calls, sorted by -self_s then name; Kineto's USDT lines dropped
```

Rules a caller must know:

- A profiled run is slower than a plain one by about half a microsecond per operator call on this laptop (ch. 1):
  measure with `measure` or `interleave`, attribute with `profile_table`, never time with the profiler on.
- A printed table of measured rows must not be sorted by a measured time: the output gate reruns measured steps with
  their digits masked, so the order of rows must not depend on the timings (ch. 1 prints a rank column instead).
- A difference of a few per cent is near the noise floor here: compare with `interleave` and `ratio_interval`.

## FROZEN 2026-11-27 13:59: lab/cachesim.py

sha256 9e4245ce97c4361f1bf14397b77a843a1525bf7c3f3e94c882fa9a032a0665ce

Tests: `code/lab/tests/test_cachesim.py` (9 tests, under a second; numpy only). Counts, never times. Used by ch. 2,
12 and 13.

```python
LAPTOP = (("L1", 49152, 12), ("L2", 2097152, 16), ("L3", 25165824, 12))   # (name, bytes, ways); lines of 64 bytes
Cache(size, line=64, ways=8, name="cache", prefetch_next=False)   # set-associative, LRU; .sets .counts (LevelCounts)
    .contains(n) .lookup(n) -> bool .fill(n, dirty=False) -> (victim, was_dirty) .mark_dirty(n) .reset()
Hierarchy([Cache, ...])                       # closest first, one line size; non-exclusive, write-back
    .run(addresses, writes=None) -> Counts    # byte addresses in program order (numpy or list); writes: bool array
    .access_line(n, write=False) -> level index that hit (len(levels) for memory)
    .counts() -> Counts   .reset()
Counts: .levels {name: LevelCounts} c["L1"]  .accesses .memory_reads .memory_writes .memory_bytes .report()
LevelCounts: accesses hits misses writebacks prefetches  .hit_rate .miss_rate
laptop(levels=3, prefetch_next=False) -> Hierarchy   # this laptop's data caches, from LAPTOP
from_sys(cpu=0, levels=3) -> Hierarchy               # the caches /sys/devices/system/cpu/cpu<cpu>/cache describes
```

Rules a caller must know:

- A set is (address // line) % sets: plain modulo indexing, so power-of-two strides conflict in every level, the L3
  included. A real L3 hashes addresses over its slices and partly escapes; say so when comparing with a timing.
- An access is charged to the line of its first byte. A run of accesses to the same line counts as one lookup plus
  sure L1 hits (counts are identical to access-by-access LRU; tested).
- A level that misses receives the line; outer levels never evict inner ones. A write marks the line dirty in L1;
  a dirty line evicted from a level is written into the next (not counted as an access) or to memory.
- prefetch_next: on a miss of line n, line n + 1 is brought into that level and those closer, counted as prefetches.
- About half a million distinct-line accesses a second: keep traces to a few million.

## FROZEN 2026-11-27 15:20: lab/roofline.py

sha256 63850230d05d336f22ad04c68b093bc5a857d913d76dff4b4062718ba183a635

Tests: `code/lab/tests/test_roofline.py` (4 tests, numpy only). The model only: it measures nothing. Used by ch. 5,
11, 13, 24 and 28.

```python
Roof(peak_flops, bandwidth, name="roof")        # frozen dataclass; FLOP/s and bytes/s, both > 0
    .ridge() -> float                            # machine balance, FLOP per byte: peak / bandwidth
    .attainable(intensity) -> float | ndarray    # min(peak, bandwidth * intensity), FLOP/s
    .predict(flops, nbytes) -> float | ndarray   # seconds: max(flops / peak, nbytes / bandwidth)
    .limit(flops, nbytes) -> "memory" | "compute"   # scalars; a tie at the ridge is "compute"
    .efficiency(flops, nbytes, seconds)          # predicted / measured seconds: 1 on the roof, > 1 above it
    str(roof)                                    # "name: 156.2 GFLOP/s, 23.6 GB/s, ridge 6.62 FLOP/byte"
intensity(flops, nbytes) -> float | ndarray      # FLOPs per byte; 0 bytes gives inf
utilisation(flops, seconds, peak_flops)          # flops / seconds / peak: MFU with the model's FLOPs, HFU with
                                                 # every FLOP executed (recomputation included)
```

Rules a caller must know:

- The answer is only as good as the bytes the caller counts: say which memory (DRAM, HBM, a cache) and whether they
  are compulsory bytes or every byte moved. A point above the roof means the bytes did not all come from that memory.
- One Roof per memory level and per kind of arithmetic (FP32 lanes, a matrix unit, ...): the model has one of each.
- A measured roof is itself a measurement: on this laptop the single-core triad varies by about 10 % between runs.

## FROZEN 2026-11-28 00:23: lab/netsim.py

sha256 0f9eef25873617977a5a6ed625b78b8380b921afb4b6a4f27d0d825ea0a40761

Tests: `code/lab/tests/test_netsim.py` (10 tests, standard library only, under a second). A flow-level model: it
measures nothing. Used by ch. 21, 22, 24 and 28. The docstring says what is modelled and what is not.

```python
GB = 1e9; GiB = 2**30; gbps(gigabits) -> bytes per second   # link rates are quoted in decimal gigabits
Network()
    .host(name, overhead=0.0)           # sends and receives, never forwards; overhead: seconds a flow pays once
    .switch(name)                       # forwards
    .link(a, b, bandwidth, latency=0.0, duplex=True)   # bytes/s and seconds; duplex: a second link b -> a,
                                                       # with its own full bandwidth
    .route(src, dst) -> [names]         # fewest hops through switches; ties go to the links added first
    .shortest_paths(src, dst, limit=None) -> [[names]]   # every fewest-hop path, route()'s first (for ECMP)
    .path_links(path) -> [Link]   .alpha(path) -> seconds   .bottleneck(path) -> Link
    .links {(a, b): Link}   .kinds {name: "host" | "switch"}   .overhead {host: seconds}
Link(src, dst, bandwidth, latency)      # frozen dataclass, one direction
Flow(src, dst, nbytes, start=0.0, name=None, path=None)   # name defaults to f"f{i}" by position; path: names
simulate(net, flows, start=0.0) -> Result
    .finish {name: seconds}  .time (the last finish)  .rates [(t, {name: bytes/s})] at every change
    .link_bytes {(a, b): bytes}  .paths {name: [names]}
run_phases(net, [[flows], [flows], ...], start=0.0) -> (seconds, [Result])   # phase k starts when k-1 has ended
max_min_rates(flows, links_of, capacity) -> {flow: rate}   # progressive filling on abstract links
```

Rules a caller must know:

- A lone flow takes overhead + the latencies of its links + nbytes / its slowest bandwidth: alpha + n beta, exactly.
  Latency is paid once per flow, not per packet or per hop of a message; model a train of messages as phases.
- Rates are max-min fair at every instant and change only when a flow starts or ends. No queue ever forms and no
  byte is dropped: incast shows as slow completion, never as loss. Queue sizes are the caller's arithmetic.
- Routing is static: every flow between one pair takes route()'s path unless it names its own. A permutation on a
  fat tree needs the caller to spread paths over shortest_paths().
- Contention inside a host (memory, a PCIe switch shared by two devices) exists only if it is a link of the network.
- Numbers are as good as the bandwidths and latencies given: name their tier (published, measured) where printed.

## FROZEN 2026-11-28 02:25: lab/perfmodel.py

sha256 b19c0fff1bcd696e7e4c233beb3cddf5b6dfffb956cc10767eb80fd51c29616a

Tests: `code/lab/tests/test_perfmodel.py` (8 tests, under a second). A model: it measures nothing. Written with ch. 24;
used by ch. 27 and 28, open to Books 21-22. The docstring says what is modelled and what is not.

```python
Op(name, flops, nbytes, count=1)                 # frozen; one call's FLOPs and bytes, and the calls in a step
Hardware(name, peak_flops, bandwidth, op_overhead=0.0, utilisation=1.0)   # frozen
    .op_time(op)        # count * (max(flops / (peak * utilisation), nbytes / bandwidth) + op_overhead)
    .compute_time(ops)  # the sum over ops     .with_(**changes) -> a copy
calls(ops) -> int                                # sum of counts: what op_overhead multiplies
gpt_ops(cfg, B, T, dtype_bytes=4, train=True) -> [Op]   # lab.gpt's step: forward (lab.accounting's FLOP rules + a
                                                 # cross-entropy of 4 per logit); backward = 2x each forward op's
                                                 # FLOPs and bytes, name + ", backward"; one AdamW Op last
fit_overhead(steps, measured, hw) -> seconds     # least-squares op_overhead, the rest of hw held
ring_all_reduce(nbytes, ranks, alpha, bandwidth)   # 2 (P-1) (alpha + n / P / bandwidth); 0 below 2 ranks
tree_all_reduce(nbytes, ranks, alpha, bandwidth)   # 2 ceil(log2 P) (alpha + n / bandwidth)
netsim_ring(net, order, nbytes, route=None)      # 2 (P-1) x one lab.netsim phase of P neighbour flows of n / P
overlapped(compute, comm, overlap)               # compute + comm - overlap * min(compute, comm); 0 <= overlap <= 1
bubble_fraction(stages, microbatches)            # (K-1) / (M+K-1), GPipe's; Narayanan's t_pb / t_id is (K-1) / M
pipeline_time(stage_time, stages, microbatches)  # (M+K-1) stage times
megatron_flops(B, s, layers, h, V); megatron_params(layers, h, V, s)   # Narayanan et al. 2021, eqs (3) and (2)
training_seconds(tokens, params, gpus, per_gpu_flops)   # 8 T P / (n X)
sensitivity(f, base, spread=0.25) -> {name: (f at (1-spread)x, f at (1+spread)x)}   # one input at a time
```

Rules a caller must know: bytes are counted once per operator (no cache, no fusion); utilisation is one number for
every operator; a chapter that prints a prediction names the tier of each input (measured, published, assumed).
