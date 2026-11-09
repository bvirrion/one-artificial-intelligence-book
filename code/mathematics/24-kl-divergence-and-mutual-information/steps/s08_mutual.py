"""Mutual information: how far a joint table is from the product of its margins."""
import numpy as np
from s03_jensen import kl


def entropy_bits(p):
    p = np.asarray(p).ravel()
    return -(p[p > 0] * np.log2(p[p > 0])).sum()


if __name__ == "__main__":
    joint = np.array([[0.30, 0.10],
                      [0.10, 0.50]])
    rows, cols = joint.sum(axis=1), joint.sum(axis=0)
    product = np.outer(rows, cols)
    print("margins:", rows, cols)
    print("product of margins:", product.ravel())
    print(f"I(X; Y) = KL(joint || product) = {kl(joint.ravel(), product.ravel()):.4f} bits")
    print(f"H(X) + H(Y) - H(X, Y) = {entropy_bits(rows) + entropy_bits(cols) - entropy_bits(joint):.4f} bits")
