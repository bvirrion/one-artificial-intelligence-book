"""Small changes add, each scaled by its local slope. How good is that?"""
import numpy as np


def f(v):
    return v[0] ** 2 * v[1] + np.sin(v[1])


def grad(v):
    return np.array([2 * v[0] * v[1], v[0] ** 2 + np.cos(v[1])])


for point in ((1.0, 2.0), (-0.7, 1.3)):
    v = np.array(point)
    print("at", point, " gradient", grad(v).round(4))
    last = None
    for dv in (np.array([0.1, 0.05]), np.array([0.05, 0.025]), np.array([0.025, 0.0125]), np.array([0.0125, 0.00625])):
        change = f(v + dv) - f(v)
        predicted = grad(v) @ dv
        error = abs(change - predicted)
        ratio = "" if last is None else f"  error fell by {last / error:.2f}"
        print(f"  step {dv}: change {change:9.6f}  sum of slopes {predicted:9.6f}{ratio}")
        last = error
