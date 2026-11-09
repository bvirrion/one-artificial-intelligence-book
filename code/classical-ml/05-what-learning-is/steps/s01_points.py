import numpy as np


def sample(n, rng):
    """A noisy sine on the unit interval: the source we pretend not to know."""
    x = rng.uniform(0, 1, n)
    return x, np.sin(2 * np.pi * x) + rng.normal(0, 0.25, n)


rng = np.random.default_rng(0)
x, y = sample(10, rng)
for a, b in zip(x, y, strict=True):
    print(f"x = {a:.3f}  y = {b:+.3f}")
