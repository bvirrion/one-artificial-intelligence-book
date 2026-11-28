"""s11 without the barrier inside the loop: a thread may read buf[tid + s] before its
owner has added into it. The answer depends on the order the threads run in."""
import numpy as np
from lab.gpusim import Device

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
        s //= 2
    if tid == 0:
        partial[t.blockIdx.x] = buf[0]


if __name__ == "__main__":
    blocks = (n + THREADS - 1) // THREADS
    for schedule in ("ordered", "reversed", 1, 2):
        partial = dev.empty(blocks, name="partial")
        c = dev.launch(block_sum, blocks, THREADS, n, x, partial, schedule=schedule)
        total = dev.to_host(partial).sum()
        exact = n * (n + 1) // 2
        print(f"schedule {schedule!s:8s}: sum {total:8.0f} (exact {exact}), races {c.races}")
    for example in c.race_examples[:2]:
        print("race:", example)
