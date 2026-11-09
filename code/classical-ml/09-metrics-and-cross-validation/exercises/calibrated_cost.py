"""Exercise 8: the threshold that minimises a cost."""
import common  # noqa: F401
import numpy as np
from s02_confusion import scored


def main(cost_miss=100.0, cost_alarm=1.0):
    y, score = scored(n=100000)
    grid = np.logspace(-4, 0, 41)
    bills = [cost_miss * np.sum((score < t) & (y == 1)) + cost_alarm * np.sum((score >= t) & (y == 0)) for t in grid]
    best = int(np.argmin(bills))
    formula = cost_alarm / (cost_alarm + cost_miss)
    at = cost_miss * np.sum((score < formula) & (y == 1)) + cost_alarm * np.sum((score >= formula) & (y == 0))
    at_half = cost_miss * np.sum((score < 0.5) & (y == 1)) + cost_alarm * np.sum((score >= 0.5) & (y == 0))
    return float(grid[best]), float(bills[best]), formula, float(at), float(at_half)


if __name__ == "__main__":
    print(main())
