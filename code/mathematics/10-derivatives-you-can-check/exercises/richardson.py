"""Exercise 7: combine two central differences to cancel the h squared term."""
import math


def central(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def richardson(f, x, h):
    return (4 * central(f, x, h / 2) - central(f, x, h)) / 3


x, exact = 1.0, math.cos(1.0)
print(f"{'h':>7}{'central error':>15}{'combined error':>16}")
for h in (1e-1, 1e-2, 1e-3, 1e-4):
    print(f"{h:7.0e}{abs(central(math.sin, x, h) - exact):15.2e}{abs(richardson(math.sin, x, h) - exact):16.2e}")
