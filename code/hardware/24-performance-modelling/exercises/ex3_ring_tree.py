"""Exercise 24.3: ring against tree all-reduce on s05's network (8 ranks, 1 Gb/s, alpha 50 us):
the time of each for message sizes from 1 kB to 100 MB, and the size where they cross."""
from lab.perfmodel import ring_all_reduce, tree_all_reduce

P, ALPHA, BW = 8, 50e-6, 1e9 / 8
for n in (1e3, 1e4, 1e5, 1e6, 1e7, 1e8):
    r, t = ring_all_reduce(n, P, ALPHA, BW), tree_all_reduce(n, P, ALPHA, BW)
    print(f"{n:>11,.0f} bytes: ring {r * 1e3:9.3f} ms, tree {t * 1e3:9.3f} ms, {'ring' if r < t else 'tree'}")
lo, hi = 1.0, 1e8
while hi - lo > 1:
    mid = (lo + hi) / 2
    lo, hi = (lo, mid) if ring_all_reduce(mid, P, ALPHA, BW) < tree_all_reduce(mid, P, ALPHA, BW) else (mid, hi)
print(f"the ring wins from {hi:,.0f} bytes")
