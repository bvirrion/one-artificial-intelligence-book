"""s03 without the bounds check: the 24 extra threads of the last block index past
the arrays; the simulator stops at the first one and names the thread and the index."""
import numpy as np
from lab.gpusim import Device, MemoryFault

dev = Device()
n = 1000
host_x = np.arange(n, dtype=np.float32)
host_y = np.full(n, 2.0, dtype=np.float32)
x = dev.array(host_x, name="x")                  # cudaMemcpy host to device
y = dev.array(host_y, name="y")


def saxpy(t, n, a, x, y):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    y[i] = a * x[i] + y[i]


threads = 256
blocks = (n + threads - 1) // threads
try:
    dev.launch(saxpy, blocks, threads, n, np.float32(3.0), x, y)
except MemoryFault as fault:
    print("MemoryFault:", fault)
