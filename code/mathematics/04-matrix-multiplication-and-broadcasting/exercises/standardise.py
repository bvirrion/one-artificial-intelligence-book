"""Exercise 5: standardise each column, then each row, without a loop."""
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(6, 4)) * np.array([1.0, 10.0, 100.0, 1000.0]) + np.array([5.0, -5.0, 50.0, 0.0])

Z = (X - X.mean(axis=0)) / X.std(axis=0)
print("column means:", Z.mean(axis=0).round(12))
print("column stds: ", Z.std(axis=0).round(12))
R = X - X.mean(axis=1, keepdims=True)
print("X.mean(axis=1) has shape", X.mean(axis=1).shape)
print("keepdims gives", X.mean(axis=1, keepdims=True).shape)
print("row means:   ", R.mean(axis=1).round(9))
