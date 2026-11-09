"""Rows of X as data points: X @ w is one dot product per row."""
import numpy as np

rng = np.random.default_rng(2)
X = rng.normal(size=(5, 3)).round(2)
w = np.array([1.0, -2.0, 0.5])

by_hand = np.array([row @ w for row in X])
print("X has shape", X.shape, " w has shape", w.shape)
print("one dot per row:", by_hand)
print("X @ w:          ", X @ w)

W = np.array([[1.0, 0.0], [-2.0, 1.0], [0.5, 3.0]])
print("X @ W has shape", (X @ W).shape, "- one column of scores per column of W")
print("X.T @ X has shape", (X.T @ X).shape, "- every pair of features")
print("X @ X.T has shape", (X @ X.T).shape, "- every pair of data points")
