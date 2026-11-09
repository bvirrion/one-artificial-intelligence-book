"""Exercise 6: gradient descent on a quadratic with a delayed gradient, x(t+1) = x(t) - a x(t - d).

The largest stable a, by bisection on the roots of the characteristic polynomial."""
import numpy as np


def stable(a, d):
    """All roots of z^(d+1) - z^d + a = 0 inside the unit circle."""
    return bool(np.all(np.abs(np.roots([1.0, -1.0] + [0.0] * (d - 1) + [a] if d else [1.0, a - 1.0])) < 1))


print("delay d   largest stable a = rate x curvature   2 sin(pi / (2 (2d + 1)))   a x d")
for d in (0, 1, 2, 4, 8, 16, 32):
    lo, hi = 0.0, 2.5
    for _ in range(60):  # bisection on the boundary
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if stable(mid, d) else (lo, mid)
    print(f"{d:7d}   {lo:35.4f}   {2 * np.sin(np.pi / (2 * (2 * d + 1))):24.4f}   {lo * d:5.2f}")
