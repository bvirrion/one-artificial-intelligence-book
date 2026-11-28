"""s13's divergent barrier on lab.gpusim: the barrier inside `if tid < s`. Threads 128
to 255 never reach it, and the simulator stops instead of waiting for them forever."""
import numpy as np
from lab.gpusim import BarrierDivergence, Device

THREADS = 256
dev = Device()
n = 1000
host_x = np.arange(1, n + 1, dtype=np.float32)
x = dev.array(host_x, name="x")


def block_sum(t, n, x, partial):
    buf = t.shared("buf", THREADS)
    tid = t.threadIdx.x
    i = t.blockIdx.x * THREADS + tid
    buf[tid] = x[i] if i < n else 0.0
    yield t.syncthreads()
    s = THREADS // 2
    while s > 0:
        if tid < s:
            buf[tid] += buf[tid + s]
            yield t.syncthreads()
        s //= 2
    if tid == 0:
        partial[t.blockIdx.x] = buf[0]


if __name__ == "__main__":
    blocks = (n + THREADS - 1) // THREADS
    partial = dev.empty(blocks, name="partial")
    try:
        dev.launch(block_sum, blocks, THREADS, n, x, partial)
    except BarrierDivergence as stuck:
        print("BarrierDivergence:", stuck)
