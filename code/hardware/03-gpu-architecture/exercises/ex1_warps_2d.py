"""Exercise 1: in a 16 x 16 block, and in a 32 x 8 block, which threads share a warp? Threads are numbered
x first, then y."""
import numpy as np
from lab.gpusim import Device

dev = Device()
for shape in ((16, 16), (32, 8)):
    nx, ny = shape
    warp = dev.zeros((ny, nx), dtype=np.int32)

    def who(t, warp):
        warp[t.threadIdx.y, t.threadIdx.x] = t.warp

    dev.launch(who, 1, shape, warp)
    w = dev.to_host(warp)
    rows = {k: sorted({y for y in range(ny) if k in w[y]}) for k in range(nx * ny // 32)}
    print(f"block {nx} x {ny}: " + ", ".join(f"warp {k} rows {r}" for k, r in rows.items()))
