"""The running mean of coin flips."""
import numpy as np

rng = np.random.default_rng(0)
flips = rng.random(1_000_000) < 0.5
running = np.cumsum(flips) / np.arange(1, flips.size + 1)
for n in (10, 100, 1_000, 10_000, 100_000, 1_000_000):
    print(f"after {n:>9} flips: {running[n - 1]:.5f}   off by {abs(running[n - 1] - 0.5):.5f}")
