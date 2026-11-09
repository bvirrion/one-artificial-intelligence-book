"""Exercise 8: greedy from 2 with step 0.1 when the worst arm jumps to 1.0, with and without noise in the rewards."""
import numpy as np
from common import functions

f = functions()


def run(noisy, optimistic=2.0, runs=1000, pulls=3000, seed=8):
    rng = np.random.default_rng(seed)
    means = rng.uniform(0.0, 1.0, size=(runs, 10))
    rows = np.arange(runs)
    worst = means.argmin(axis=1)
    estimates = np.full((runs, 10), optimistic)
    counts = np.zeros((runs, 10))
    gaps, found = np.zeros((runs, pulls)), np.zeros(runs)
    for t in range(pulls):
        a = f["greedy"](estimates, counts, t, rng)
        r = f["pull"](means, a, rng) if noisy else means[rows, a]
        gaps[:, t] = means.max(axis=1) - means[rows, a]
        estimates[rows, a] += 0.1 * (r - estimates[rows, a])
        if t == 1499:
            means = means.copy()
            means[rows, worst] = 1.0
        elif t > 1499:
            found = np.maximum(found, a == worst)
    return gaps[:, -500:].mean(), found.mean(), estimates.max(axis=1).mean()


for noisy in (True, False):
    regret, found, _ = run(noisy)
    print(f"rewards {'win or lose' if noisy else 'the exact mean'}: regret per pull, last 500: {regret:.3f}; "
          f"runs that found the risen arm: {found:.3f}")
