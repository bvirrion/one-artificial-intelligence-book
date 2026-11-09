"""A seed inside the loop."""
import numpy as np

rolls = []
for _ in range(10):
    rng = np.random.default_rng(0)
    rolls.append(int(rng.integers(1, 7)))
print("ten rolls, reseeded each time:", rolls)
print("frequency of a six:", rolls.count(6) / 10)

rng = np.random.default_rng(0)
print("ten rolls, seeded once:       ", rng.integers(1, 7, size=10).tolist())
