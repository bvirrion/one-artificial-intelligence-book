"""Misses per element of the column sum, counted on the laptop's three levels, for square
matrices whose rows are `pitch` floats apart. The first 64 columns only: every later group
of 16 columns repeats their pattern."""
import numpy as np
from lab.cachesim import laptop

COLUMNS = 64


def column_order(n, pitch):
    i, j = np.meshgrid(np.arange(n), np.arange(COLUMNS), indexing="ij")
    return (i * pitch + j).T.ravel() * 4      # byte addresses, column by column


print(f"{'n':>5s} {'pitch':>6s} {'row bytes':>10s} {'L1':>6s} {'L2':>6s} {'L3':>6s}", end="")
print("  misses per element")
for n, pitch in ((256, 256), (256, 272), (1024, 1024), (1024, 1040), (4096, 4096),
                 (4096, 4112)):
    counts = laptop().run(column_order(n, pitch))
    per = [counts[level].misses / counts.accesses for level in ("L1", "L2", "L3")]
    print(f"{n:5d} {pitch:6d} {pitch * 4:10,d} {per[0]:6.3f} {per[1]:6.3f} {per[2]:6.3f}")
