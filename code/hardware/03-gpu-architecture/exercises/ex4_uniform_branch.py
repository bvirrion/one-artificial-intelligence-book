"""Exercise 4: the branch of s03 on the thread's parity, against a branch on the parity of its warp."""
import numpy as np
from lab.gpusim import Device

dev = Device()
x = dev.array(np.arange(1024, dtype=np.float32))
y = dev.empty(1024)


def by_thread(t, x, y):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i % 2 == 0:
        y[i] = 2 * x[i] + 1
    else:
        y[i] = 2 * x[i] - 1


def by_warp(t, x, y):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if (i // 32) % 2 == 0:
        y[i] = 2 * x[i] + 1
    else:
        y[i] = 2 * x[i] - 1


for kernel in (by_thread, by_warp):
    c = dev.launch(kernel, 8, 128, x, y)
    print(f"{kernel.__name__:9s}: warp instructions {c.warp_instructions:3d}, "
          f"SIMT efficiency {c.simt_efficiency:.2f}")
