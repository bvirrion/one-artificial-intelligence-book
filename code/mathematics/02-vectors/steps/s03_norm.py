import math

import numpy as np


def norm(v):
    total = 0.0
    for x in v:
        total += x * x
    return math.sqrt(total)


v = np.array([3.0, 4.0])
print("by loop:", norm(v))
print("np.linalg.norm:", np.linalg.norm(v))

w = np.array([1.0, 2.0, 2.0, 4.0])
print("in four dimensions:", norm(w), np.linalg.norm(w))

p, q = np.array([1.0, 2.0]), np.array([4.0, 6.0])
print("distance from p to q:", np.linalg.norm(q - p))
print("2 * v has norm:", np.linalg.norm(2 * v))
print("unit vector:", v / np.linalg.norm(v), np.linalg.norm(v / np.linalg.norm(v)))
