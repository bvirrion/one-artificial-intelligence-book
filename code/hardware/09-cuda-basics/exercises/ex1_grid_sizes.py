"""The grid for n elements at a block size: blocks, threads launched, threads with no element,
and the share of the last warp's lanes that work. Arithmetic, checked against gpusim on one case."""
from lab.gpusim import Device

for n in (1000, 1024, 1025, 100_000):
    for threads in (128, 256, 1024):
        blocks = (n + threads - 1) // threads
        idle = blocks * threads - n
        last = n % 32 or 32
        print(f"n {n:6d}, block {threads:4d}: {blocks:4d} blocks, {blocks * threads:6d} threads,"
              f" {idle:4d} idle, last warp {last:2d}/32 busy")

dev = Device()
y = dev.zeros(1025)


def mark(t, n, y):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    if i < n:
        y[i] = 1.0


c = dev.launch(mark, (1025 + 255) // 256, 256, 1025, y)
print(f"gpusim, n 1025, block 256: {c.threads} threads, {int(dev.to_host(y).sum())} written,"
      f" {c.warps} warps")
