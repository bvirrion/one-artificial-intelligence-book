"""A step along +g goes up, and a step along -g goes down."""
import numpy as np


def f(v):
    return v[0] ** 2 + 2 * v[1] ** 2


def grad(v):
    return np.array([2 * v[0], 4 * v[1]])


for sign, name in ((1, "along +g"), (-1, "along -g")):
    v = np.array([2.0, 1.0])
    print(name)
    for step in range(6):
        print(f"  step {step}: f = {f(v):.6g}")
        v = v + sign * 0.1 * grad(v)
