"""How wrong is a simulation? Repeat it, at each size, and measure."""
import numpy as np

rng = np.random.default_rng(1)
truth = 1 / 6
print("        N  typical error  error * sqrt(N)")
for n in (100, 1_000, 10_000, 100_000, 1_000_000):
    estimates = []
    for _ in range(100):
        rolls = rng.integers(1, 7, size=(n, 2))
        estimates.append((rolls.sum(axis=1) == 7).mean())
    error = np.sqrt(((np.array(estimates) - truth) ** 2).mean())
    print(f"{n:>9}  {error:13.6f}  {error * np.sqrt(n):15.3f}")
print("sqrt(p (1 - p)):", round(float(np.sqrt(truth * (1 - truth))), 3))
