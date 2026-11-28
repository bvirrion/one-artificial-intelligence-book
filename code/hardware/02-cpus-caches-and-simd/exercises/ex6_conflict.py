"""Exercise 6: conflict or capacity? The first 64 columns of a 1,024 by 1,024 column sum, on an L2 of 2 MiB with
16 ways (the laptop's), with 2,048 ways (one set: fully associative), and on a 2 MiB L2 that is twice as large."""
import numpy as np
from lab.cachesim import Cache, Hierarchy

i, j = np.meshgrid(np.arange(1024), np.arange(64), indexing="ij")
cols = (i * 1024 + j).T.ravel() * 4
for name, size, ways in (("16-way", 2**21, 16), ("fully associative", 2**21, 32768), ("16-way, 4 MiB", 2**22, 16)):
    c = Hierarchy([Cache(size, 64, ways, "L2")]).run(cols)
    print(f"{name:18s} {size // (64 * ways):5d} sets: "
          f"misses an element {c['L2'].misses / c.accesses:.3f}")
