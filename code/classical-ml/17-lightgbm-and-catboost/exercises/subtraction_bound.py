"""Exercise 2: with the subtraction trick, rows visited per level are at most half of the naive count."""
import numpy as np
from s01_histogram import bin_edges
from s02_subtraction import grow, histograms
from sklearn.datasets import load_breast_cancer


def main():
    X, y = load_breast_cancer(return_X_y=True)
    B = np.stack([np.searchsorted(bin_edges(X[:, j], 63), X[:, j], side="right") for j in range(30)], 1)
    g, h = 0.5 - y, np.full(len(y), 0.25)
    rows = np.arange(len(y))
    out = {}
    for depth in (1, 2, 3, 4, 5, 6):
        visits = {"naive": 0, "subtraction": 0, "equal": 0, "splits": 0}
        grow(B, g, h, rows, histograms(B, g, h, rows, 64), depth, 64, visits)
        out[depth] = (visits["naive"], visits["subtraction"], visits["splits"])
    return out


if __name__ == "__main__":
    print(main())
