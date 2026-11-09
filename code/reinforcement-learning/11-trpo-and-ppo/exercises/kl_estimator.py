"""Exercise 2: two estimates of KL(old || new) from samples of the old policy: -log r, and r - 1 - log r."""
import numpy as np

rng = np.random.default_rng(0)
old, new = np.array([0.5, 0.3, 0.2]), np.array([0.4, 0.45, 0.15])
exact = (old * np.log(old / new)).sum()
a = rng.choice(3, size=1_000_000, p=old)
r = new[a] / old[a]
for name, x in (("-log r", -np.log(r)), ("r - 1 - log r", r - 1 - np.log(r))):
    print(f"{name:14s} mean {x.mean():.5f}  sd {x.std():.4f}  smallest {x.min():+.4f}")
print(f"exact KL {exact:.5f}; mean of r - 1 = {(r - 1).mean():+.5f}")
