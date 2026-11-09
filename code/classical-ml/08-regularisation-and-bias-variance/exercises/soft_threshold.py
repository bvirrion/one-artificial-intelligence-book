"""Exercise 2: soft thresholding, against a brute-force minimum in one dimension."""
import common  # noqa: F401
import numpy as np
from s06_coordinate import soft


def main():
    rows = []
    grid = np.linspace(-5, 5, 100001)
    for a, t in ((3.0, 1.0), (0.5, 1.0), (-2.0, 0.5)):
        brute = grid[np.argmin(0.5 * (grid - a) ** 2 + t * np.abs(grid))]
        rows.append((a, t, float(soft(a, t)), float(brute)))
    return rows


if __name__ == "__main__":
    for row in main():
        print(f"a {row[0]:.1f}  t {row[1]:.1f}  soft {row[2]:.1f}  brute {row[3]:.4f}")
