"""Each thread reads one float at x[i * stride]: the 32-byte sectors a warp's request moves,
against the 128 bytes its 32 threads use, for strides of 1 to 32 floats."""
import numpy as np
from lab.gpusim import Device

dev = Device()
x = dev.array(np.ones(32 * 1024, dtype=np.float32))
y = dev.empty(1024)


def gather(t, x, y, stride):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    y[i] = x[i * stride]


print("stride  requests  sectors  a request  bytes moved  used")
for stride in (1, 2, 4, 8, 16, 32):
    c = dev.launch(gather, 8, 128, x, y, stride)
    moved = c.global_load_sectors * 32
    print(f"{stride:6d} {c.global_load_requests:9d} {c.global_load_sectors:8d} "
          f"{c.global_load_sectors // c.global_load_requests:10d} {moved:12,d} "
          f"{c.global_load_bytes / moved:6.1%}")
