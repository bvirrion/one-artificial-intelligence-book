"""The cost of the wrong model: cross-entropy minus entropy."""
import numpy as np


def cross_entropy(p, q):
    return -(p * np.log2(q)).sum()


def kl(p, q):
    return cross_entropy(p, q) - cross_entropy(p, p)


p = np.array([0.5, 0.5])
for heads in (0.5, 0.6, 0.9, 0.99):
    q = np.array([heads, 1 - heads])
    print(f"fair coin modelled as {heads:4.2f} heads: H(p, q) = {cross_entropy(p, q):.4f}   "
          f"H(p) = {cross_entropy(p, p):.4f}   KL = {kl(p, q):.4f} bits")
