"""Exercise 5: the analyst of s04 on data where 20 of the 4000 variables carry a signal."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from reuse import analyst  # noqa: E402

KS = (10, 20, 50, 200)


def with_signal(seed, n=4000, d=4000, strength=0.06):
    rng = np.random.default_rng(seed)
    sets = []
    for _ in range(3):
        x = rng.standard_normal((n, d), dtype=np.float32)
        y = rng.choice(np.float32([-1, 1]), n)
        x[:, :20] += np.float32(strength) * y[:, None]
        sets.append((x, y))
    return sets


for reuse in (False, True):
    rows = np.mean([analyst(with_signal(s), KS, reuse, seed=s) for s in range(5)], axis=0)
    print("thresholdout" if reuse else "standard holdout")
    print("   k  training  reported  fresh")
    for k, (train, said, fresh) in zip(KS, rows, strict=True):
        print(f"{k:>4}  {train:8.3f}  {said:8.3f}  {fresh:5.3f}")
