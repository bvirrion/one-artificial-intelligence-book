import numpy as np


def entropy(counts):
    p = np.asarray(counts, dtype=float) / np.sum(counts)
    p = p[p > 0]
    return float(np.sum(p * np.log2(1 / p)))


def gini(counts):
    p = np.asarray(counts, dtype=float) / np.sum(counts)
    return float(1 - np.sum(p**2))


if __name__ == "__main__":
    for counts in ([5, 5], [9, 1], [10, 0], [4, 3, 3]):
        print(f"{str(counts):10s} entropy {entropy(counts):.3f} bits   Gini {gini(counts):.3f}")
