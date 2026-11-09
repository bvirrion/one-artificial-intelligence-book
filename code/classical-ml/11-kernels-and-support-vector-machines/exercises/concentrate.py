"""Exercise 2: the relative spread of distances from a query, against the dimension."""
import common  # noqa: F401
import numpy as np


def main(n=4000, seeds=5):
    rows = []
    for d in (2, 10, 100, 1000):
        spread = []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            gaps = np.linalg.norm(rng.random((n, d)) - rng.random(d), axis=1)
            spread.append(gaps.std() / gaps.mean())
        rows.append((d, float(np.mean(spread))))
    return rows


if __name__ == "__main__":
    for d, s in main():
        print(f"d {d:5d}  std/mean {s:.4f}  times sqrt(d) {s * d ** 0.5:.3f}")
