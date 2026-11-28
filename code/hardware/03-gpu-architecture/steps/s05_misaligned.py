"""The coalesced read of s04, shifted by `offset` floats: a warp's 128 bytes may no longer start
on a 32-byte sector."""
import numpy as np
from lab.gpusim import Device

dev = Device()
x = dev.array(np.ones(1024 + 32, dtype=np.float32))
y = dev.empty(1024)


def shifted(t, x, y, offset):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    y[i] = x[i + offset]


for offset in (0, 1, 8, 32):
    c = dev.launch(shifted, 8, 128, x, y, offset)
    per = c.global_load_sectors // c.global_load_requests
    used = c.global_load_bytes / (c.global_load_sectors * 32)
    print(f"offset {offset:2d} floats: {per} sectors a request, {used:6.1%} of the bytes used")
