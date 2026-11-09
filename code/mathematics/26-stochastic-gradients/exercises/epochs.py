import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_full import best_loss, make_data  # noqa: E402
from s03_sgd import sgd  # noqa: E402

for n in (1_000, 100_000):
    rng = np.random.default_rng(22)
    never = np.mean([len(np.setdiff1d(np.arange(n), rng.integers(0, n, n))) / n for _ in range(20)])
    print(f"n = {n:>6}: share never drawn in n draws with replacement {never:.4f}   "
          f"(1 - 1/n)^n = {(1 - 1 / n) ** n:.4f}")


def with_replacement(x, y, rate, passes, seed=1):
    rng, w = np.random.default_rng(seed), np.zeros(x.shape[1])
    for _ in range(passes * (len(y) // 32)):
        i = rng.integers(0, len(y), 32)
        w = w - rate * 2 * x[i].T @ (x[i] @ w - y[i]) / 32
    return w


for n, passes in ((1_000, 300), (100_000, 6)):
    x, y = make_data(n=n)
    best = best_loss(x, y)
    for rate in (0.1, 0.01):
        shuffled = np.mean((x @ sgd(x, y, 32, rate, passes)[0] - y) ** 2) - best
        drawn = np.mean((x @ with_replacement(x, y, rate, passes) - y) ** 2) - best
        print(f"n = {n:>6}, rate {rate}, {passes} passes: excess with shuffling {shuffled:.1e}, "
              f"with replacement {drawn:.1e}")
