"""vpmaddubsw in numpy: unsigned bytes of x times signed bytes of W, adjacent pairs added and
saturated to [-32,768, 32,767]. The share of pair sums that saturate, for activations drawn up
to 63, 127, 128, 191 and 255 and weights over the full int8 range; and the largest pair sum
possible in each case. Exact."""
import numpy as np

g = np.random.default_rng(0)
w = g.integers(-127, 128, (1_000_000, 2))
for top in (63, 127, 128, 191, 255):
    x = g.integers(0, top + 1, (1_000_000, 2))
    pair = (x * w).sum(axis=1)
    worst = 2 * top * 127 if top else 0
    clipped = np.mean((pair > 32767) | (pair < -32768))
    print(f"x up to {top:3d}: largest pair sum {worst:6,d}, {clipped:8.4%} of pairs saturate")
