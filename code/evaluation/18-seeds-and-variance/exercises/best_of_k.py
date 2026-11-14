"""Exercise 5: the bias of reporting the best of k seeds, from the 100 runs, against the
normal distribution's expected maximum of k draws."""
import random
import sys
from pathlib import Path
from statistics import NormalDist, mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from digits import RECIPE, acc, runs, same  # noqa: E402

scores = [100 * acc(b) for b in runs(RECIPE, same(100))]
mu, sd = mean(scores), stdev(scores)
rng, normal = random.Random(0), NormalDist()
print(f"{'k':>3}{'runs, points':>14}{'normal, points':>16}")
for k in (1, 2, 3, 5, 10, 20):
    runs_bias = mean(max(rng.sample(scores, k)) for _ in range(4000)) - mu
    gauss = mean(max(normal.samples(k, seed=rng.random())) for _ in range(4000)) * sd
    print(f"{k:>3}{runs_bias:>+14.2f}{gauss:>+16.2f}")
