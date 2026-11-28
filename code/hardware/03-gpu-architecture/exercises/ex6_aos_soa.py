"""Exercise 6: 1,024 particles of four floats (x, y, z, mass); a kernel reads only x. Stored as an
array of structures (x y z m x y z m ...) or as a structure of arrays (all x, then all y, ...)."""
import numpy as np
from lab.gpusim import Device

N = 1024
dev = Device()
aos = dev.array(np.ones(4 * N, dtype=np.float32))
soa = dev.array(np.ones(4 * N, dtype=np.float32))
out = dev.empty(N)


def read_x_aos(t, p, out):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    out[i] = p[4 * i]


def read_x_soa(t, p, out):
    i = t.blockIdx.x * t.blockDim.x + t.threadIdx.x
    out[i] = p[i]


for name, kernel, p in (("array of structures", read_x_aos, aos),
                        ("structure of arrays", read_x_soa, soa)):
    c = dev.launch(kernel, 8, 128, p, out)
    print(f"{name}: load sectors {c.global_load_sectors:4d}, "
          f"{c.global_load_bytes / (32 * c.global_load_sectors):.0%} of the bytes moved used")
