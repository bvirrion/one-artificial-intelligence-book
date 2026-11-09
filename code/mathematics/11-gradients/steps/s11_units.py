"""Rewrite one input in other units: the steepest direction moves."""
import numpy as np


def f_metres(v):
    return v[0] ** 2 + 2 * v[1] ** 2


def grad_metres(v):
    return np.array([2 * v[0], 4 * v[1]])


def grad_km(w):
    return np.array([2 * w[0], 4 * w[1] * 1000 ** 2])


def angle(d):
    return np.degrees(np.arctan2(d[1], d[0])).round(2)


v = np.array([2.0, 1.0])
w = np.array([2.0, 0.001])
g1 = grad_metres(v)
g2 = grad_km(w)
back = np.array([g2[0], g2[1] * 1000])
print("gradient, y in metres:", g1, " direction on the ground:", angle(g1), "degrees")
print("gradient, y in km:    ", g2, " direction on the ground:", angle(back), "degrees")
print("same point, same hill, same value:", f_metres(v), 2.0 ** 2 + 2 * (0.001 * 1000) ** 2)
