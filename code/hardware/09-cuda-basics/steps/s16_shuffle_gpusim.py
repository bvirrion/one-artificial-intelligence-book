"""s15 on lab.gpusim, beside s11's shared-memory tree: the same sum, and what each costs in
counted warp instructions, shared-memory requests and barriers. `v = yield t.shfl_down(v, d)`
is __shfl_down_sync; a helper that shuffles is a generator too, called with `yield from`."""
import numpy as np
from lab.gpusim import Device
from s11_reduce_gpusim import block_sum

THREADS = 256
dev = Device()
n = 1000
x = dev.array(np.arange(1, n + 1, dtype=np.float32), name="x")


def warp_sum(t, v):
    d = 16
    while d > 0:
        v += yield t.shfl_down(v, d)
        d //= 2
    return v


def block_sum_shfl(t, n, x, partial):
    warp_sums = t.shared("warp_sums", THREADS // 32)
    tid = t.threadIdx.x
    lane, warp = tid % 32, tid // 32
    i = t.blockIdx.x * THREADS + tid
    v = yield from warp_sum(t, x[i] if i < n else 0.0)
    if lane == 0:
        warp_sums[warp] = v
    yield t.syncthreads()
    if warp == 0:
        v = yield from warp_sum(t, warp_sums[lane] if lane < THREADS // 32 else 0.0)
        if lane == 0:
            partial[t.blockIdx.x] = v


if __name__ == "__main__":
    fields = ["warp_instructions", "shared_load_requests", "shared_store_requests", "barriers",
              "shuffles"]
    blocks = (n + THREADS - 1) // THREADS
    for kernel in (block_sum, block_sum_shfl):
        partial = dev.empty(blocks, name="partial")
        c = dev.launch(kernel, blocks, THREADS, n, x, partial)
        counts = "  ".join(f"{f} {getattr(c, f)}" for f in fields)
        print(f"{kernel.__name__:14s} sum {dev.to_host(partial).sum():.0f}")
        print(f"  {counts}")
