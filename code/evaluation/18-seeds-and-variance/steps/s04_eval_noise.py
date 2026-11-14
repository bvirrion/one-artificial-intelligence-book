from math import sqrt
from statistics import mean, stdev

import numpy as np
from digits import CONTROL, RECIPE, acc, runs, same

new = np.array([[c == "1" for c in b] for b in runs(RECIPE, same(100))], dtype=float)
old = np.array([[c == "1" for c in b] for b in runs(CONTROL, same(100))], dtype=float)
weights = np.random.default_rng(0).multinomial(300, [1 / 300] * 300, size=2000) / 300  # items


def show(name, seeds, items):
    print(f"{name:<22}{100 * seeds:>8.2f}{100 * items:>8.2f}")


print(f"{'sd, in points':<22}{'seeds':>8}{'items':>8}")
p = mean(acc(b) for b in runs(RECIPE, same(100)))
show("one run", stdev(new.mean(1)), sqrt(p * (1 - p) / 300))
show("mean of 100 runs", stdev(new.mean(1)) / 10, (weights @ new.mean(0)).std(ddof=1))
diff = new - old
one_pair = ((weights @ diff.T).var(0, ddof=1).mean()) ** 0.5  # averaged over the 100 pairs
show("warm-up, one pair", stdev(diff.mean(1)), one_pair)
show("warm-up, 100 pairs", stdev(diff.mean(1)) / 10, (weights @ diff.mean(0)).std(ddof=1))
print(f"images on which the 100 pairs ever disagree: {int((diff != 0).any(0).sum())} of 300")
