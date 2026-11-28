"""Random reads over 512 MiB, from a buffer on 4 KiB pages and from one on 2 MiB pages, at
four working-set sizes: the time per read and how many times faster the huge pages are, with
an interval. First, how much of each buffer the kernel backed with huge pages. Measured on the
laptop."""
import numpy as np
from lab.timing import interleave, ratio_interval
from pages import buffer, huge_mib, random_reads

MIB, N = 2**20, 2**22                                         # 4 Mi random reads per call
small = buffer(512 * MIB, huge=False)
huge = buffer(512 * MIB, huge=True)
print(f"backed by huge pages: 4 KiB buffer {huge_mib(small):.0f} MiB of 512, "
      f"2 MiB buffer {huge_mib(huge):.0f} MiB of 512")
rng = np.random.default_rng(0)
print(f"{'working set':>11s} {'4 KiB pages ns':>15s} {'2 MiB pages ns':>15s} "
      f"{'faster [95% interval]':>22s}")
for mib in (8, 32, 128, 512):
    idx = rng.integers(0, mib * MIB // 4, N)
    runs = interleave({"small": random_reads(small, idx), "huge": random_reads(huge, idx)},
                      rounds=9, repeat=3)
    r, lo, hi = ratio_interval(runs["huge"], runs["small"])   # small's time over huge's
    print(f"{mib:7d} MiB {1e9 * runs['small'].median / N:15.2f} "
          f"{1e9 * runs['huge'].median / N:15.2f} {r:10.2f} [{lo:.2f}, {hi:.2f}]")
