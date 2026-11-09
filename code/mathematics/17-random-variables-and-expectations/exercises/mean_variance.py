"""The variance of a mean of n independent terms."""
import numpy as np


def run(n, rows=100_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(1, 7, size=(rows, n)).astype(float)
    return x.mean(axis=1).var()


if __name__ == "__main__":
    for n in (1, 4, 16, 64):
        print(f"n = {n:>3}: variance of the mean {run(n):.4f}  (35/12)/n = {35 / 12 / n:.4f}")
