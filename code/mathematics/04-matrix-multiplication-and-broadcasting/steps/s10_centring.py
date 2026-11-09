"""Subtract each column's mean: the right axis, and the wrong one."""
import numpy as np

rng = np.random.default_rng(3)
X = rng.normal(size=(5, 3)) + np.array([10.0, -20.0, 5.0])

right = X - X.mean(axis=0)
print("column means after centring:", right.mean(axis=0).round(12))
try:
    X - X.mean(axis=1)
except ValueError as err:
    print("non-square, wrong axis:", err)

S = rng.normal(size=(3, 3)) + np.array([10.0, -20.0, 5.0])
wrong = S - S.mean(axis=1)
print("square, wrong axis, no error. shape", wrong.shape)
print("column means:", wrong.mean(axis=0).round(4))
print("what it should be:", (S - S.mean(axis=0)).mean(axis=0).round(12))
