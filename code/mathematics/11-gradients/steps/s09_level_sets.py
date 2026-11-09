"""The gradient is perpendicular to the level set."""
import numpy as np


def grad(v):
    return np.array([2 * v[0], 4 * v[1]])


print(f"{'t':>5}{'point':>18}{'f':>7}{'g dot tangent':>15}")
for t in (0.3, 1.1, 2.0, 4.0):
    v = np.array([2 * np.cos(t), np.sqrt(2) * np.sin(t)])
    tangent = np.array([-2 * np.sin(t), np.sqrt(2) * np.cos(t)])
    value = v[0] ** 2 + 2 * v[1] ** 2
    print(f"{t:5.1f}{v.round(3)!s:>18}{value:7.3f}{grad(v) @ tangent:15.1e}")
