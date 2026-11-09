"""Exercise 2: repeated inputs with different labels set a floor no polynomial can pass."""
import common  # noqa: F401
import numpy as np
from numpy.polynomial import chebyshev


def main():
    rng = np.random.default_rng(11)
    grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    x = np.concatenate([grid, grid])
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.25, 10)
    first, second = y[:5], y[5:]
    floor = np.mean((first - second) ** 2) / 4
    fit = chebyshev.chebfit(2 * x - 1, y, 4)
    reached = np.mean((chebyshev.chebval(2 * x - 1, fit) - y) ** 2)
    return floor, reached


if __name__ == "__main__":
    floor, reached = main()
    print(f"floor {floor:.4f}, degree 4 reaches {reached:.4f}")
