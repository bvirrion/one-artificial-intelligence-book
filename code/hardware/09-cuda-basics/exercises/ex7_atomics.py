"""Finishing the grid's sum: every thread adds its element to one total with atomicAdd, against
one atomicAdd per block of s16's partial sums. Integers stored as floats give exact sums in any
order; values of mixed sizes do not, and the order of the atomics changes the last bits."""
import common  # noqa: F401
import numpy as np
from lab.gpusim import Device
from s16_shuffle_gpusim import block_sum_shfl

THREADS, n = 256, 1000
dev = Device()
blocks = (n + THREADS - 1) // THREADS


def all_atomic(t, n, x, total):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i < n:
        t.atomic_add(total, 0, x[i])


def add_partials(t, m, partial, total):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i < m:
        t.atomic_add(total, 0, partial[i])


rng = np.random.default_rng(0)
for name, host in (("integers", np.arange(1, n + 1, dtype=np.float32)),
                   ("mixed sizes", (rng.standard_normal(n) * 10.0 ** rng.integers(-4, 5, n))
                    .astype(np.float32))):
    x = dev.array(host)
    results = set()
    for schedule in ("ordered", "reversed", 1, 2, 3):
        total = dev.zeros(1)
        c = dev.launch(all_atomic, blocks, THREADS, n, x, total, schedule=schedule)
        results.add(float(dev.to_host(total)[0]))
    print(f"{name:11s}, one atomic per element: {c.atomics} atomics,"
          f" {len(results)} distinct totals over 5 schedules")
    partial, total = dev.empty(blocks), dev.zeros(1)
    dev.launch(block_sum_shfl, blocks, THREADS, n, x, partial)
    c = dev.launch(add_partials, 1, 32, blocks, partial, total)
    print(f"{name:11s}, one atomic per block  : {c.atomics} atomics")
