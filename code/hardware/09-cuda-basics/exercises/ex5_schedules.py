"""s12's reduction without its barrier, under 20 shuffled schedules: how many distinct sums,
how many right. Then the barrier replaced by __syncwarp(): enough for the steps inside a warp
(s < 32), not for the steps whose partner is in another warp."""
import common  # noqa: F401
from lab.gpusim import Device
from s12_no_barrier import THREADS, block_sum, n, x

dev = Device()
exact = n * (n + 1) // 2
blocks = (n + THREADS - 1) // THREADS
sums = []
for seed in range(20):
    partial = dev.empty(blocks)
    c = dev.launch(block_sum, blocks, THREADS, n, x, partial, schedule=seed)
    sums.append(float(dev.to_host(partial).sum()))
print(f"no barrier, 20 schedules: {len(set(sums))} distinct sums, {sums.count(exact)} right,"
      f" races {c.races} each time")


def block_sum_warp(t, n, x, partial):
    buf = t.shared("buf", THREADS)
    tid = t.threadIdx.x
    i = t.blockIdx.x * THREADS + tid
    buf[tid] = x[i] if i < n else 0.0
    yield t.syncthreads()
    s = THREADS // 2
    while s > 0:
        if tid < s:
            buf[tid] += buf[tid + s]
        yield t.syncwarp()
        s //= 2
    if tid == 0:
        partial[t.blockIdx.x] = buf[0]


for schedule in ("ordered", 1):
    partial = dev.empty(blocks)
    c = dev.launch(block_sum_warp, blocks, THREADS, n, x, partial, schedule=schedule)
    print(f"__syncwarp, schedule {schedule!s:7s}: sum {dev.to_host(partial).sum():.0f}"
          f" (exact {exact}), races {c.races}")
print("first race:", c.race_examples[0])
