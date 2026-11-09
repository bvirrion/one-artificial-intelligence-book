"""Exercise 1: k = 1 on its own training rows, with and without duplicated rows of different labels."""
import common  # noqa: F401
import numpy as np
from s01_knn import knn_predict, moons


def main():
    X, y, _, _ = moons()
    clean = float(np.mean(knn_predict(X, y, X, 1) == y))
    A, b = np.r_[X, X[:40]], np.r_[y, 1 - y[:40]]
    return clean, float(np.mean(knn_predict(A, b, A, 1) == b))


if __name__ == "__main__":
    print("k = 1 on its own rows {:.3f}, with 40 contradicting copies {:.3f}".format(*main()))
