"""The weekend problem: what each part is worth as a share of the full recipe's gain, alone
(added to the bare recipe), last (removed from the full one) and averaged over the 24 orders
of adding the parts, with 95% intervals from resampling the seeds."""
import itertools
import math
import random
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ablate import BARE, PARTS, runs  # noqa: E402

CELLS = list(itertools.product((0, 1), repeat=4))
data = {b: runs({**BARE, **dict(zip(PARTS, b, strict=True))}) for b in CELLS}


def shares(seeds):
    """Each part's alone, last and order-averaged gain over the full gain, from these seeds."""
    s = {b: mean(data[b][i] for i in seeds) for b in CELLS}
    gain = s[(1, 1, 1, 1)] - s[(0, 0, 0, 0)]
    out = {}
    for k, p in enumerate(PARTS):
        on = tuple(int(j == k) for j in range(4))
        off = tuple(int(j != k) for j in range(4))
        steps = [s[b] - s[b[:k] + (0,) + b[k + 1:]] for b in CELLS if b[k]]
        weights = [1 / (4 * math.comb(3, sum(b) - 1))  # Shapley weights
                   for b in CELLS if b[k]]
        out[p] = ((s[on] - s[(0, 0, 0, 0)]) / gain, (s[(1, 1, 1, 1)] - s[off]) / gain,
                  sum(w * d for w, d in zip(weights, steps, strict=True)) / gain)
    return out, gain


point, gain = shares(range(10))
rng = random.Random(0)
boot = [shares([rng.randrange(10) for _ in range(10)])[0] for _ in range(2000)]
print(f"full gain {gain:+.2f} points; shares of it, with 95% intervals over seeds")
print(f"{'part':<9}{'alone':>22}{'last':>22}{'averaged over orders':>24}")
for p in PARTS:
    cols = []
    for j in range(3):
        x = sorted(b[p][j] for b in boot)
        cols.append(f"{100 * point[p][j]:+5.0f}% "
                    f"[{100 * x[50]:+4.0f}, {100 * x[1949]:+4.0f}]")
    print(f"{p:<9}{cols[0]:>22}{cols[1]:>22}{cols[2]:>24}")
print(f"sums: alone {100 * sum(v[0] for v in point.values()):.0f}%, last "
      f"{100 * sum(v[1] for v in point.values()):.0f}%, averaged "
      f"{100 * sum(v[2] for v in point.values()):.0f}%")
