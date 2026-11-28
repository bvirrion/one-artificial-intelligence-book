"""The same work as 100 launches of 256 threads or one launch of 25,600: the bytes are equal;
what differs is the number of launches, each with a fixed cost on the host and the device."""
import numpy as np
from lab.gpusim import Device

N, PIECES = 256, 100
BANDWIDTH = 1555e9                       # A100 whitepaper, bytes a second
LAPTOP = 23e9                            # chapter 2's measured stride pass, bytes a second

dev = Device()
x = dev.array(np.ones(N * PIECES, dtype=np.float32))
y = dev.empty(N * PIECES)


def scale(t, x, y, start):
    i = start + t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    y[i] = 2 * x[i]


pieces = [dev.launch(scale, 1, N, x, y, k * N) for k in range(PIECES)]   # one block each
small = pieces[0]
for c in pieces[1:]:
    small = small + c                                   # counters add up
big = dev.launch(scale, PIECES, N, x, y, 0)             # 100 blocks in one launch
for name, c in (("100 small kernels", small), ("1 batched kernel", big)):
    print(f"{name:17s}: launches {c.launches:3d}, warps {c.warps}, "
          f"bytes moved {c.global_bytes_moved:,}")
moved = big.global_bytes_moved
gpu, cpu = moved / BANDWIDTH, moved / LAPTOP
print(f"at the published bandwidth: {gpu * 1e6:.2f} us; at the laptop's: {cpu * 1e6:.1f} us")
print(f"100 launches lose to the laptop if one costs over {(cpu - gpu) / PIECES * 1e6:.2f} us")
