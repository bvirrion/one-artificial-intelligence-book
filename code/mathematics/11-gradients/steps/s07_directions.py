"""The slope along a unit vector is g dot u, for every direction."""
import numpy as np


def f(v):
    return v[0] ** 2 * v[1] + np.sin(v[1])


def grad(v):
    return np.array([2 * v[0] * v[1], v[0] ** 2 + np.cos(v[1])])


v = np.array([1.0, 2.0])
g = grad(v)
h = 1e-5
print("g:", g.round(4), " length:", np.linalg.norm(g).round(4), " angle:", np.degrees(np.arctan2(g[1], g[0])).round(1))
print(f"{'angle':>6}{'g dot u':>11}{'measured':>11}")
for degrees in range(0, 360, 45):
    t = np.radians(degrees)
    u = np.array([np.cos(t), np.sin(t)])
    measured = (f(v + h * u) - f(v - h * u)) / (2 * h)
    print(f"{degrees:6d}{g @ u:11.6f}{measured:11.6f}")
