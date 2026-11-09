"""Weights known only up to a constant: divide by their sum, and measure the bias that buys."""
import math

import numpy as np

rng = np.random.default_rng(11)


def unnormalised(x):
    return np.exp(-0.5 * x ** 2)


print("     n   mean of the estimates   bias    its standard error   bias times n")
for n in (5, 20, 100):
    x = rng.normal(0.0, 2.0, size=(20_000, n))
    w = unnormalised(x) / np.exp(-0.5 * (x / 2) ** 2)
    est = (w * x ** 2).sum(axis=1) / w.sum(axis=1)
    bias = est.mean() - 1
    se = est.std(ddof=1) / np.sqrt(est.size)
    print(f"{n:>6}   {est.mean():>20.4f}   {bias:>7.4f}   {se:>19.4f}   {bias * n:>12.3f}")
print("the constant we never needed:", round(math.sqrt(2 * math.pi), 4))
