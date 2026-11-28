"""s02's kernel in Python on lab.gpusim, line for line: the same index arithmetic and the same
bounds check. n is 1,000, so the last of 4 blocks of 256 threads has 24 threads with no work."""
import numpy as np
from lab.gpusim import Device

dev = Device()
n = 1000
host_x = np.arange(n, dtype=np.float32)
host_y = np.full(n, 2.0, dtype=np.float32)
x = dev.array(host_x, name="x")                  # cudaMemcpy host to device
y = dev.array(host_y, name="y")


def saxpy(t, n, a, x, y):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i < n:
        y[i] = a * x[i] + y[i]


threads = 256
blocks = (n + threads - 1) // threads
c = dev.launch(saxpy, blocks, threads, n, np.float32(3.0), x, y)
result = dev.to_host(y)                          # cudaMemcpy device to host
print(f"grid {blocks} x {threads} = {blocks * threads} threads for n = {n}")
print("equals numpy:", np.array_equal(result, 3.0 * host_x + host_y))
print(c.report(["threads", "warps", "warp_instructions", "simt_efficiency",
                "global_load_sectors", "global_store_sectors"]))
