"""Exercise 5: a block sums 256 floats in shared memory, halving the active threads at each step.
Interleaved: thread k works if k is a multiple of 2s. Strided: thread k works on element 2sk.
Sequential: thread k works if k < s, on elements k and k + s."""
import numpy as np
from lab.gpusim import Device

dev = Device()
x = dev.array(np.arange(256, dtype=np.float32))


def interleaved(t, x, out):
    buf = t.shared("buf", 256)
    k = t.threadIdx.x
    buf[k] = x[k]
    yield t.syncthreads()
    s = 1
    while s < 256:
        if k % (2 * s) == 0:
            buf[k] = buf[k] + buf[k + s]
        yield t.syncthreads()
        s *= 2
    if k == 0:
        out[0] = buf[0]


def strided(t, x, out):
    buf = t.shared("buf", 256)
    k = t.threadIdx.x
    buf[k] = x[k]
    yield t.syncthreads()
    s = 1
    while s < 256:
        j = 2 * s * k
        if j < 256:
            buf[j] = buf[j] + buf[j + s]
        yield t.syncthreads()
        s *= 2
    if k == 0:
        out[0] = buf[0]


def sequential(t, x, out):
    buf = t.shared("buf", 256)
    k = t.threadIdx.x
    buf[k] = x[k]
    yield t.syncthreads()
    s = 128
    while s > 0:
        if k < s:
            buf[k] = buf[k] + buf[k + s]
        yield t.syncthreads()
        s //= 2
    if k == 0:
        out[0] = buf[0]


for kernel in (interleaved, strided, sequential):
    out = dev.empty(1)
    c = dev.launch(kernel, 1, 256, x, out)
    print(f"{kernel.__name__:11s}: sum {dev.to_host(out)[0]:.0f}, warp instructions "
          f"{c.warp_instructions:4d}, SIMT efficiency {c.simt_efficiency:.2f}, "
          f"bank conflicts {c.bank_conflicts:3d}")
