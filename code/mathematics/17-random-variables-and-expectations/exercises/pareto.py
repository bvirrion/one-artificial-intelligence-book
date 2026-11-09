"""Pareto by the inverse CDF; a mean needs alpha > 1, and a variance needs alpha > 2."""
import numpy as np


def sample(alpha, n, rng):
    return (1 - rng.random(n)) ** (-1 / alpha)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("alpha  exact mean  three means of 1e6 rows      the same over the rows' variance")
    for alpha in (3.0, 1.5, 0.9):
        exact = alpha / (alpha - 1) if alpha > 1 else float("inf")
        rows = [sample(alpha, 1_000_000, rng) for _ in range(3)]
        means = " ".join(f"{r.mean():9.3f}" for r in rows)
        spreads = " ".join(f"{r.var():10.3g}" for r in rows)
        print(f"{alpha:>5}  {exact:>10.3f}  {means}   {spreads}")
