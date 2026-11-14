"""Weekend problem: for each training length, the spread of a paired seed difference over
seeds 0-9, the seeds needed to refute 'adds at least 0.1 point' with 80% probability if the
true effect is zero, and what that design costs in optimiser steps."""
import sys
from math import ceil
from pathlib import Path
from statistics import NormalDist, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from recipe import NEW, cost, runs  # noqa: E402

z = NormalDist().inv_cdf
print(f"{'epochs':>6}{'sd (points)':>13}{'seeds':>7}{'steps':>10}")
for epochs in (5, 10, 20, 40):
    cfg = {**NEW, "epochs": epochs}
    a, b = runs(cfg, range(10)), runs({**cfg, "warmup": 0}, range(10))
    sd = stdev(x - y for x, y in zip(a, b, strict=True))
    n = ceil(((z(0.975) + z(0.80)) * sd / 0.001) ** 2)
    print(f"{epochs:>6}{100 * sd:>13.2f}{n:>7}{2 * n * cost(cfg):>10}")
