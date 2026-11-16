"""Exercise 8: how often each estimator's 95 % bootstrap interval holds the truth,
over 30 worlds with opt-in by growth (selection 1) and 200 resamples each."""
import numpy as np
from kit import ESTIMATORS, bootstrap, load, prepare

hold = {k: [] for k in ESTIMATORS}
for seed in range(30):
    m = prepare(load(seed=seed))
    for name, f in ESTIMATORS.items():
        _, low, high = bootstrap(m, f, reps=200, seed=seed)
        hold[name].append(low <= 0.08 <= high)
for name, h in hold.items():
    print(f"{name:11s}: the interval holds +0.08 in {np.mean(h):.2f} of 30 worlds")
