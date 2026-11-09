"""Roll a die many times, and count."""
import numpy as np

rng = np.random.default_rng(0)
rolls = rng.integers(1, 7, size=100_000)
print("first ten:", rolls[:10])
counts = np.bincount(rolls, minlength=7)[1:]
print("counts:", counts)
print("frequencies:", (counts / rolls.size).round(4))
print("1/6 =", round(1 / 6, 4))
