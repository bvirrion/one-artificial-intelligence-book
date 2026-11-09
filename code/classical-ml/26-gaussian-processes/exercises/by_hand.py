"""Exercise 1: two exact values, an RBF with length-scale 1; the predictive at x = 0.5 and x = 2, by hand."""
import numpy as np


def main():
    x, y = np.array([0.0, 1.0]), np.array([1.0, -1.0])
    k = lambda a, b: np.exp(-np.subtract.outer(a, b) ** 2 / 2)  # noqa: E731
    K = k(x, x)
    out = [round(K[0, 1], 4)]
    for at in (0.5, 2.0):
        ks = k(x, np.array([at]))[:, 0]
        out.append((np.round(ks, 4).tolist(), round(ks @ np.linalg.solve(K, y), 4),
                    round(1 - ks @ np.linalg.solve(K, ks), 4)))
    return out


if __name__ == "__main__":
    print(main())
