"""Weekend problem: the speed-up of the closed loop over random search at an equal budget of
60 hours: hits found by the loop over hits found at random, 100 runs each, with a 95 %
interval from resampling the runs, as the measurement noise grows."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import simlab  # noqa: E402

lab = simlab.Lab()
rand = np.array([lab.hits[simlab.random_search(lab, 60, np.random.default_rng(s))].sum()
                 for s in range(100)])
print(f"random search: {rand.mean():.2f} hits in 60 hours (expected 0.60)")
boot = np.random.default_rng(0)
for noise in (0.05, 0.3, 1.0, 2.0, 4.0, 8.0):
    lab.noise = noise
    loop = np.array([lab.hits[simlab.closed_loop(lab, 60, np.random.default_rng(s))[0]]
                     .sum() for s in range(100)])
    ratios = [loop[boot.integers(0, 100, 100)].mean()
              / rand[boot.integers(0, 100, 100)].mean()
              for _ in range(2000)]
    low, high = np.percentile(ratios, [2.5, 97.5])
    print(f"noise {noise:4.2f}: loop {loop.mean():.2f} hits, speed-up "
          f"{loop.mean() / rand.mean():.1f} ({low:.1f} to {high:.1f})")
