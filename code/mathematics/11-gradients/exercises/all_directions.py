"""Exercise 7: slopes along every line through 0, and still no additive rule."""
import numpy as np


def f(x, y):
    return x * x * y / (x ** 4 + y * y) if (x, y) != (0.0, 0.0) else 0.0


def slope_along(t, h=1e-6):
    c, s = np.cos(t), np.sin(t)
    return (f(h * c, h * s) - f(-h * c, -h * s)) / (2 * h)


if __name__ == "__main__":
    print(f"{'angle':>6}{'measured slope':>16}{'cos^2 / sin':>13}")
    for degrees in (30, 45, 60, 120, 150):
        t = np.radians(degrees)
        print(f"{degrees:6d}{slope_along(t):16.6f}{np.cos(t) ** 2 / np.sin(t):13.6f}")
    print("slope along each axis:", slope_along(0.0), slope_along(np.pi / 2))
    for x in (1e-1, 1e-3, 1e-5):
        print(f"on the curve y = x^2, at x = {x:.0e}: f = {f(x, x * x):.3f}")
