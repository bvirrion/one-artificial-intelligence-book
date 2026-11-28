"""s10's block sum on lab.gpusim. The kernel synchronises, so it is a generator: `yield
t.syncthreads()` is __syncthreads(). Four blocks of 256 threads sum 1,000 integers stored as
floats, so the exact answer is known and any lost or doubled term shows."""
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
        yield t.syncthreads()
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
    print(c.report(["barriers", "warp_instructions", "simt_efficiency", "shared_load_requests",
                    "shared_wavefronts", "bank_conflicts"]))
