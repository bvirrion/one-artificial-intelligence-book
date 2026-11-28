"""A first kernel on lab.gpusim: y = x + 1 for 256 floats, as 4 blocks of 64 threads, one
element a thread."""
import numpy as np
from lab.gpusim import Device

dev = Device()
host_x = np.arange(256, dtype=np.float32)
x = dev.array(host_x, name="x")        # a copy in device memory
y = dev.empty(256, name="y")           # device memory, poisoned with NaN until written


def add_one(t, x, y, n):               # every thread runs this, with its own t
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i < n:
        y[i] = x[i] + 1


c = dev.launch(add_one, 4, 64, x, y, 256)      # a grid of 4 blocks, 64 threads a block
result = dev.to_host(y)
print("matches numpy:", np.array_equal(result, host_x + 1))
print(c.report(["blocks", "threads", "warps", "warp_instructions", "thread_instructions",
                "global_load_requests", "global_load_sectors", "global_store_sectors"]))
