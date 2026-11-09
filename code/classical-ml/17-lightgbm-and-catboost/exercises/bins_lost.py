"""Exercise 1: over all 30 columns of the breast cancer table, the gain kept by histograms of 4 to 255 bins."""
import numpy as np
from s01_histogram import best_exact, best_from_histogram, bin_edges
from sklearn.datasets import load_breast_cancer


def main(bin_counts=(4, 8, 15, 31, 63, 127, 255)):
    X, y = load_breast_cancer(return_X_y=True)
    g, h = 0.5 - y, np.full(len(y), 0.25)
    exact = np.array([best_exact(X[:, j], g, h)[0] for j in range(30)])
    out = {}
    for bins in bin_counts:
        kept = np.array([best_from_histogram(X[:, j], g, h, bin_edges(X[:, j], bins))[0] for j in range(30)]) / exact
        out[bins] = (float(np.median(kept)), float(kept.min()), int(np.sum(kept > 1 - 1e-9)))
    return out


if __name__ == "__main__":
    for bins, row in main().items():
        print(bins, row)
