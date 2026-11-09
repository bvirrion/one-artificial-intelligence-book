"""Exercise 1: PCA of four points in the plane, by hand."""
import numpy as np


def main():
    X = np.array([[-3.0, -1.0], [-1.0, -1.0], [1.0, 1.0], [3.0, 1.0]])
    Xc = X - X.mean(0)
    C = Xc.T @ Xc / (len(X) - 1)
    values, vectors = np.linalg.eigh(C)
    first = vectors[:, -1] * np.sign(vectors[0, -1])
    return C.round(4).tolist(), values[::-1].round(4).tolist(), first.round(4).tolist(), \
        round(float(values[-1] / values.sum()), 4)


if __name__ == "__main__":
    print(main())
