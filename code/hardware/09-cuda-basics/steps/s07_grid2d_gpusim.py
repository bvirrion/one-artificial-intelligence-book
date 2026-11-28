"""s06's kernel on lab.gpusim for a 50 x 70 matrix: a grid of 3 x 7 blocks of 32 x 8 threads.
Every element must be written once, and no thread outside the matrix may touch it."""
import numpy as np
from lab.gpusim import Device

dev = Device()
rows, cols = 50, 70
rng = np.random.default_rng(0)
host_a = rng.standard_normal((rows, cols), dtype=np.float32)
host_b = rng.standard_normal((rows, cols), dtype=np.float32)
a, b = dev.array(host_a.ravel(), name="a"), dev.array(host_b.ravel(), name="b")
c = dev.empty(rows * cols, name="c")             # poisoned: an element never written stays NaN


def add2d(t, rows, cols, a, b, c):
    col = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    row = t.blockIdx.y * t.blockDim.y + t.threadIdx.y
    if row < rows and col < cols:
        k = row * cols + col
        c[k] = a[k] + b[k]


block = (32, 8)
grid = ((cols + block[0] - 1) // block[0], (rows + block[1] - 1) // block[1])
counters = dev.launch(add2d, grid, block, rows, cols, a, b, c)
result = dev.to_host(c).reshape(rows, cols)
print(f"grid {grid} of blocks {block}: {counters.threads} threads for {rows * cols} elements")
print("elements never written:", int(np.isnan(result).sum()))
print("equals numpy:", np.array_equal(result, host_a + host_b))
print(counters.report(["simt_efficiency", "global_load_requests", "global_load_sectors",
                       "global_efficiency"]))
