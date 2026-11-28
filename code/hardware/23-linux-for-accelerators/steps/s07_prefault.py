"""The same 512 MiB on 4 KiB pages, mapped with MAP_POPULATE: the kernel takes the faults inside
the mmap call, before any timing starts, and the first pass runs at the second's speed.
Measured on the laptop."""
import mmap
import time

import numpy as np
from s06_first_touch import faults

MIB = 2**20
f0, t0 = faults(), time.perf_counter()
m = mmap.mmap(-1, 512 * MIB, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | mmap.MAP_POPULATE)
print(f"mmap with MAP_POPULATE: {1e3 * (time.perf_counter() - t0):6.1f} ms, "
      f"{faults() - f0:7,d} page faults")
x = np.frombuffer(m, np.float32)
for n in (1, 2):
    f0, t0 = faults(), time.perf_counter()
    x[:] = 1.0
    took = time.perf_counter() - t0
    print(f"pass {n}: {1e3 * took:6.1f} ms, {faults() - f0:7,d} page faults")
