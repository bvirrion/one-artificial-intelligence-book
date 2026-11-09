"""Exercise: the gradient of softmax followed by cross-entropy."""
import numpy as np
from scipy.special import logsumexp


def loss(z, target):
    return -(z[target] - np.log(np.exp(z).sum()))


rng = np.random.default_rng(8)
z, target, h = rng.normal(size=5), 2, 1e-6
q = np.exp(z) / np.exp(z).sum()
formula = q - np.eye(5)[target]
numeric = np.array([(loss(z + h * e, target) - loss(z - h * e, target)) / (2 * h) for e in np.eye(5)])
print("formula:", np.round(formula, 6))
print(f"largest gap to the central difference: {np.abs(formula - numeric).max():.1e}")
print(f"sum of the gradient: {formula.sum():.1e}")
print(f"loss at z = 0 with 10 classes: {loss(np.zeros(10), 0):.4f} = ln 10 = {np.log(10):.4f}")
big = np.array([1000.0, 0.0, -1000.0])
print("naive loss at large logits:", loss(big, 1))
print("with log-sum-exp:", -(big[1] - logsumexp(big)))
