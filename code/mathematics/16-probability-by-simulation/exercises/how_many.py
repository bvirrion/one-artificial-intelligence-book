"""How many samples, for a typical error of 0.001?"""
import numpy as np


def needed(p=1 / 6, error=0.001):
    return p * (1 - p) / error ** 2


def measured(n, repeats=200, seed=0):
    rng = np.random.default_rng(seed)
    estimates = rng.binomial(n, 1 / 6, size=repeats) / n
    return np.sqrt(((estimates - 1 / 6) ** 2).mean())


if __name__ == "__main__":
    print("N needed:", round(needed()))
    print("typical error measured at that N:", round(measured(round(needed())), 5))
    print("N for p = 0.001, same absolute error:", round(needed(0.001)))
    print("N for p = 0.001, an error of 10% of p:", round(needed(0.001, 0.0001)))
