"""Chapter 2's 1/sqrt(d), made exact: the variance of a dot product, and the size of a cosine."""
import numpy as np


def measure(d, rows=100_000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(rows, d))
    b = rng.normal(size=(rows, d))
    dots = (a * b).sum(axis=1)
    cosines = dots / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return dots.var(), cosines.std()


if __name__ == "__main__":
    print("   d  Var(a.b)  std of the cosine  1/sqrt(d)")
    for d in (10, 100, 1000):
        rows = 100_000 if d < 1000 else 20_000
        variance, spread = measure(d, rows)
        print(f"{d:>4}  {variance:>8.1f}  {spread:>17.4f}  {1 / d ** 0.5:>9.4f}")
