"""Two Poisson processes merged: the rates add."""
import numpy as np


def run(a=2.0, b=1.0, rows=100_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.poisson(a, size=rows)
    y = rng.poisson(b, size=rows)
    return (x + y)


if __name__ == "__main__":
    merged = run()
    zero = (merged == 0).mean()
    print(f"mean {merged.mean():.4f}  variance {merged.var():.4f}  P(0) {zero:.4f}  exp(-3) {np.exp(-3):.4f}")
    rng = np.random.default_rng(1)
    first = rng.exponential(1 / 2.0, size=200_000)
    second = rng.exponential(1 / 1.0, size=200_000)
    print(f"the first arrival of the two: mean {np.minimum(first, second).mean():.4f}  (1/3 = {1 / 3:.4f})")
    print(f"which is from the faster process: {(first < second).mean():.4f}  (2/3 = {2 / 3:.4f})")
