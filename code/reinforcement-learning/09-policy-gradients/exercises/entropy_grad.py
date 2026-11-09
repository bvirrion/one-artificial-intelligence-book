"""Exercise 6: the gradient of a softmax's entropy, against finite differences."""
import numpy as np


def entropy(theta):
    pi = np.exp(theta - theta.max())
    pi /= pi.sum()
    return -(pi * np.log(pi)).sum(), pi


theta, h = np.array([1.0, -0.5, 0.3, 2.0]), 1e-6
H, pi = entropy(theta)
formula = -pi * (np.log(pi) + H)
fd = np.array([(entropy(theta + h * e)[0] - entropy(theta - h * e)[0]) / (2 * h) for e in np.eye(4)])
print(f"H {H:.4f}; formula {formula.round(6)}; finite differences {fd.round(6)}")
print(f"at the uniform policy: {(-np.full(4, 0.25) * (np.log(0.25) + np.log(4))).round(6) + 0.0}")
