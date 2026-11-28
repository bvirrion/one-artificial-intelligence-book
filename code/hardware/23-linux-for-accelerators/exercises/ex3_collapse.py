"""A buffer filled without advice, on 4 KiB pages, then MADV_COLLAPSE on its range (kernel 6.1
and later; Python names no constant for it): the kernel rebuilds the range on huge pages now,
if it can. Measured on the laptop."""
import time

import common  # noqa: F401
import numpy as np
from lab.timing import interleave, ratio_interval
from pages import buffer, huge_mib, random_reads

MADV_COLLAPSE, MIB, N = 25, 2**20, 2**22
plain = buffer(512 * MIB, huge=False)
late = buffer(512 * MIB, huge=None)
t0 = time.perf_counter()
m = late.base.obj                                             # the mmap behind the array
m.madvise(MADV_COLLAPSE, late.ctypes.data - np.frombuffer(m, np.uint8).ctypes.data, late.nbytes)
print(f"MADV_COLLAPSE took {time.perf_counter() - t0:.2f} s; backed by huge pages: "
      f"{huge_mib(late):.0f} MiB of 512")
idx = np.random.default_rng(0).integers(0, 512 * MIB // 4, N)
runs = interleave({"plain": random_reads(plain, idx), "late": random_reads(late, idx)},
                  rounds=9, repeat=3)
r, lo, hi = ratio_interval(runs["late"], runs["plain"])
print(f"faster than never advised: {r:.2f} [{lo:.2f}, {hi:.2f}]")
