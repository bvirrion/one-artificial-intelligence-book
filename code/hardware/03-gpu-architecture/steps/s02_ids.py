"""Who is who in a launch of 2 blocks of 40 threads: each thread writes down its warp and its
lane, and the host groups them."""
import numpy as np
from lab.gpusim import Device

dev = Device()
warp, lane = dev.zeros(80, dtype=np.int32), dev.zeros(80, dtype=np.int32)


def who(t, warp, lane):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x    # the thread's index in the whole grid
    warp[i] = t.warp                                    # threadIdx.x // 32
    lane[i] = t.lane                                    # threadIdx.x % 32


c = dev.launch(who, 2, 40, warp, lane)
w, ln = dev.to_host(warp), dev.to_host(lane)
for block in range(2):
    for k in range(2):
        idx = [i for i in range(block * 40, block * 40 + 40) if w[i] == k]
        first, last = idx[0], idx[-1]
        print(f"block {block}, warp {k}: threads {first % 40:2d}-{last % 40:2d}, "
              f"lanes {ln[first]}-{ln[last]}, {len(idx):2d} threads")
print(f"{c.warps} warps for {c.threads} threads: {c.warps * 32 - c.threads} lanes idle")
