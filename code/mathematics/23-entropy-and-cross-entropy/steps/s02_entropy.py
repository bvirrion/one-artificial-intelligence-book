"""Entropy: the average surprise."""
import numpy as np


def entropy(p):
    p = np.asarray(p, dtype=float)
    return -(p * np.log2(p)).sum()


for name, p in (("fair coin", [0.5, 0.5]), ("coin of bias 0.9", [0.9, 0.1]),
                ("fair die", [1 / 6] * 6), ("loaded die", [0.5, 0.1, 0.1, 0.1, 0.1, 0.1])):
    print(f"{name:>16}: {entropy(p):.4f} bits")
