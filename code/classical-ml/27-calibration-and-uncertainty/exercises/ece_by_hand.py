"""Exercise 1: ECE of ten predictions by hand, with two bins of confidence, [0.5, 0.75) and [0.75, 1]."""
import numpy as np


def main():
    conf = np.array([0.55, 0.6, 0.65, 0.7, 0.7, 0.8, 0.9, 0.95, 0.95, 0.99])
    correct = np.array([1, 0, 1, 0, 1, 1, 1, 1, 0, 1], dtype=bool)
    low = conf < 0.75
    gaps = [(np.mean(m), correct[m].mean(), conf[m].mean()) for m in (low, ~low)]
    total = sum(s * abs(a - c) for s, a, c in gaps)
    return [(round(s, 2), round(a, 3), round(c, 3)) for s, a, c in gaps], round(total, 4)


if __name__ == "__main__":
    print(main())
