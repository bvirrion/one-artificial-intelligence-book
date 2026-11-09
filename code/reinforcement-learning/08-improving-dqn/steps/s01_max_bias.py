import numpy as np

rng = np.random.default_rng(0)
DRAWS = 100000

print("actions  true best  mean of the max of the estimates   noise of each estimate: 1")
for m in (1, 2, 4, 10, 100):
    estimates = rng.normal(0.0, 1.0, size=(DRAWS, m))
    print(f"{m:7d}  {0.0:9.1f}  {estimates.max(axis=1).mean():33.3f}")
