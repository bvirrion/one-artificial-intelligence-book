"""Exercise: fewer and more nights. For 20, 40, 80 and 160 nights (two seasons for 160),
100 schedules each: how often is the strongest Lomb-Scargle period the true one, and how
often one of its daily aliases?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import stars  # noqa: E402

freqs = np.linspace(0.05, 2.05, 8000)
for nights in (20, 40, 80, 160):
    right, alias = 0, 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        if nights <= 80:
            t = stars.schedule(rng, nights)
        else:
            t = np.r_[stars.schedule(rng, 80), 365 + stars.schedule(rng, 80)]
        y = stars.brightness(t, 3.7) + 0.03 * rng.standard_normal(len(t))
        best = freqs[np.argmax(stars.lomb_scargle(t, y, freqs))]
        right += abs(1 / best - 3.7) < 0.05
        alias += min(abs(best - 1 / 3.7 - k) for k in (-2, -1, 1, 2)) < 0.01 or \
            min(abs(best + 1 / 3.7 - k) for k in (1, 2)) < 0.01
    print(f"{nights:3d} nights: true period strongest in {right} of 100, a daily alias in "
          f"{alias}")
