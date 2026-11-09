import numpy as np

rng = np.random.default_rng(0)
print("     n   unique share (mean of 200 draws)")
for n in (10, 100, 1000, 10000):
    shares = [len(np.unique(rng.integers(0, n, n))) / n for _ in range(200)]
    print(f"{n:6d}   {np.mean(shares):.4f}")
print(f"1 - 1/e  {1 - 1 / np.e:.4f}")
