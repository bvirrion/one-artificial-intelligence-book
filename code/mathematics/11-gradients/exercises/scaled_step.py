"""Exercise 8: a long bowl, and the same bowl with one input rescaled."""
import numpy as np


def steps_to(grad, x, factor, target=1e-6):
    for step in range(1, 100_000):
        x = x - factor * grad(x)
        if np.abs(x).max() < target:
            return step
    return None


if __name__ == "__main__":
    long_bowl = lambda v: np.array([2 * v[0], 200 * v[1]])  # noqa: E731
    round_bowl = lambda v: 2 * v  # noqa: E731
    print("x^2 + 100 y^2, best fixed step factor 2/(2 + 200):", steps_to(long_bowl, np.array([1.0, 1.0]), 2 / 202))
    print("x^2 + w^2 with w = 10 y, step factor 0.5:", steps_to(round_bowl, np.array([1.0, 10.0]), 0.5))
