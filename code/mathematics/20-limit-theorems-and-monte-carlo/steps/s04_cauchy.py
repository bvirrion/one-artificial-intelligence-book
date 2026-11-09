"""The running mean of Cauchy samples, next to a Gaussian's."""
import numpy as np

rng = np.random.default_rng(3)
cauchy = rng.standard_cauchy(1_000_000)
normal = rng.normal(size=1_000_000)
print("       N   Gaussian    Cauchy")
for n in (100, 10_000, 100_000, 1_000_000):
    print(f"{n:>8}  {normal[:n].mean():>9.4f}  {cauchy[:n].mean():>8.4f}")
print(f"largest Cauchy value: {np.abs(cauchy).max():.3g}")
print(f"median of the Cauchy sample: {np.median(cauchy):.4f}")
