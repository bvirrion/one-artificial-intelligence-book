"""Exercise 4: sum of squared distances to z = the same about the mean + n |mean - z|^2, checked numerically."""
import numpy as np


def main(seed=0):
    rng = np.random.default_rng(seed)
    S, z = rng.normal(size=(7, 3)), rng.normal(size=3)
    c = S.mean(0)
    left = ((S - z) ** 2).sum()
    right = ((S - c) ** 2).sum() + len(S) * ((c - z) ** 2).sum()
    return round(float(left), 6), round(float(right), 6)


if __name__ == "__main__":
    print(main())
