"""A branch on the parity of the thread's index: even lanes take one path, odd lanes the other.
The warp runs both paths, each with half its lanes masked off."""
import numpy as np
from lab.gpusim import Device

dev = Device()
x = dev.array(np.arange(1024, dtype=np.float32))
y = dev.empty(1024)


def straight(t, x, y):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    y[i] = 2 * x[i] + 1


def branchy(t, x, y):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i % 2 == 0:
        y[i] = 2 * x[i] + 1
    else:
        y[i] = 2 * x[i] + 1          # the same work, on the other path


for kernel in (straight, branchy):
    c = dev.launch(kernel, 8, 128, x, y)
    print(f"{kernel.__name__:8s}: warp instructions {c.warp_instructions:3d}, "
          f"thread instructions {c.thread_instructions:4d}, "
          f"SIMT efficiency {c.simt_efficiency:.2f}")
