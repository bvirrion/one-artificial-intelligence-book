"""Exercise 2: the distance at which f(x) and f(x + d) have correlation one half, RBF against Matern 3/2."""
import numpy as np
from scipy.optimize import brentq


def main():
    rbf = np.sqrt(2 * np.log(2))
    r = brentq(lambda r: (1 + r) * np.exp(-r) - 0.5, 0.1, 5)  # r = sqrt(3) d / length
    return round(rbf, 4), round(r, 4), round(r / np.sqrt(3), 4)


if __name__ == "__main__":
    print(main())
