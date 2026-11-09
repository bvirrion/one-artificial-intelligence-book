"""Exercise 1: counts to measures, on a small table."""
import common  # noqa: F401
import numpy as np
from s03_precision import report


def main():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    guess = np.array([1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
    return report(y, guess)


if __name__ == "__main__":
    print(main())
