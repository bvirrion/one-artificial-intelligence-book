"""The two sums of s01, fed to a simulated cache with this machine's L1 and L2 shapes,
on a 1,024 by 1,024 matrix."""
import numpy as np
from lab.cachesim import from_sys

N = 1024
i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
rows = (i * N + j).ravel() * 4      # byte addresses of a[i][j], in the row sum's order
cols = (i * N + j).T.ravel() * 4    # the same addresses, column by column

for name, addresses in (("row order", rows), ("column order", cols)):
    h = from_sys(levels=2)          # L1 48 KiB 12-way, L2 2 MiB 16-way, as /sys reports
    counts = h.run(addresses)
    print(name)
    print(counts.report())
