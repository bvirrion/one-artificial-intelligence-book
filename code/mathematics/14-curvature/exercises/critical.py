"""The flat points of x^3 - 3x + y^2, classified."""
import numpy as np


def hess(x, y):
    return np.array([[6 * x, 0.0], [0.0, 2.0]])


if __name__ == "__main__":
    for x, y in ((1.0, 0.0), (-1.0, 0.0)):
        print((x, y), "gradient", [3 * x ** 2 - 3, 2 * y], "eigenvalues", np.linalg.eigvalsh(hess(x, y)))
