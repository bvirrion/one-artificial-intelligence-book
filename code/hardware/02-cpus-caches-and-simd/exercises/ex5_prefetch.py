"""Exercise 5: the two chases of s04 at 1 MiB, one node per line, counted on an L1 of the laptop's shape with and
without a next-line prefetcher."""
import numpy as np
from lab.cachesim import Cache, Hierarchy

n = 2**20 // 64
rng = np.random.default_rng(0)
orders = {"address order": np.arange(n), "random order": rng.permutation(n)}
for name, order in orders.items():
    for prefetch in (False, True):
        h = Hierarchy([Cache(48 * 1024, 64, 12, "L1", prefetch_next=prefetch)])
        h.run(np.tile(order, 2) * 64)       # two laps: the second is the measured one in s04
        c = h.counts()
        print(f"{name:13s} prefetch {'on ' if prefetch else 'off'}: L1 misses {c['L1'].misses:6,} of "
              f"{c.accesses:,}, prefetches {c['L1'].prefetches:6,}")
