"""Exercise 4: the warm-up's effect over the 100 seeds, paired by seed and unpaired; and the
seeds each way needs to see it with 80% power."""
import sys
from math import ceil
from pathlib import Path
from statistics import NormalDist, mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from digits import CONTROL, RECIPE, acc, runs, same  # noqa: E402

new = [100 * acc(b) for b in runs(RECIPE, same(100))]
old = [100 * acc(b) for b in runs(CONTROL, same(100))]
effect = mean(new) - mean(old)
z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
sd_pair = stdev(a - b for a, b in zip(new, old, strict=True))
sd_free = (stdev(new) ** 2 + stdev(old) ** 2) ** 0.5
for name, sd in (("paired", sd_pair), ("unpaired", sd_free)):
    se = sd / 10
    print(f"{name:<9} {effect:+.2f} [{effect - 1.96 * se:+.2f}, {effect + 1.96 * se:+.2f}] "
          f"points, sd of a difference {sd:.2f}, "
          f"seeds for 80% power {ceil((z * sd / effect) ** 2)}")
