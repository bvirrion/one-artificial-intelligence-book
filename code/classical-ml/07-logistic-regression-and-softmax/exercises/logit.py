"""Exercise 1: the logit is the inverse of the sigmoid; the line where p = 0.9."""
import common  # noqa: F401
import numpy as np
from s01_blobs import blobs, sigmoid
from s04_descent import descend


def main():
    z = np.log(0.9 / 0.1)
    X, y = blobs()
    w, b = descend(X, y)
    return float(z), float(sigmoid(z)), w, b


if __name__ == "__main__":
    z, back, w, b = main()
    print(f"logit(0.9) = {z:.4f}; sigmoid of that = {back:.4f}")
    print(f"p = 0.9 on {w[0]:.3f} x1 + {w[1]:.3f} x2 + {b:.3f} = {z:.3f}")
