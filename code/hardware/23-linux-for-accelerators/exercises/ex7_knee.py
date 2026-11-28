"""s04 at seven working sets from 1 to 64 MiB, to see where 4 KiB pages start to cost: the
time per read on each and the ratio. Measured on the laptop."""
import common  # noqa: F401
import numpy as np
from lab.timing import interleave, ratio_interval
from pages import buffer, random_reads

MIB, N = 2**20, 2**22
small, huge = buffer(64 * MIB, huge=False), buffer(64 * MIB, huge=True)
rng = np.random.default_rng(0)
for mib in (1, 2, 4, 8, 16, 32, 64):
    idx = rng.integers(0, mib * MIB // 4, N)
    runs = interleave({"small": random_reads(small, idx), "huge": random_reads(huge, idx)},
                      rounds=7, repeat=3)
    r, lo, hi = ratio_interval(runs["huge"], runs["small"])
    print(f"{mib:3d} MiB: {1e9 * runs['small'].median / N:6.2f} and "
          f"{1e9 * runs['huge'].median / N:6.2f} ns, faster {r:.2f} [{lo:.2f}, {hi:.2f}]")
