"""The acceptance test, tried before any real model on three invented cases: a clear win,
a win by less than the noise, and a win by one seed only."""
import numpy as np
from accept import acceptance

rng = np.random.default_rng(1)
base = np.abs(rng.normal(0, 0.30, 2000))
cases = {"clear win": [base * 0.8 + rng.normal(0, 0.02, 2000) for _ in range(5)],
         "within noise": [base + rng.normal(-0.002, 0.10, 2000) for _ in range(5)],
         "one lucky seed": [base * (0.9 if s == 0 else 1.0) for s in range(5)]}
for name, by_seed in cases.items():
    passed, rows = acceptance(base, by_seed)
    worst = min(rows, key=lambda r: r[1])
    print(f"{name:15s}: {'PASS' if passed else 'FAIL'}; worst seed: difference "
          f"{worst[0]:+.4f}, interval {worst[1]:+.4f} to {worst[2]:+.4f}")
