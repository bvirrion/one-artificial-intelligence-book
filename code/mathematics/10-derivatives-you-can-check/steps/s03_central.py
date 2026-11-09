"""Nudge up, nudge down, two evaluations: the error falls by 100 for each factor of 10."""
import math


def forward_diff(f, x, h):
    return (f(x + h) - f(x)) / h


def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


x, exact = 1.0, math.cos(1.0)
print(f"{'h':>7}{'forward error':>16}{'central error':>16}")
for h in (1e-1, 1e-2, 1e-3):
    forward = abs(forward_diff(math.sin, x, h) - exact)
    central = abs(central_diff(math.sin, x, h) - exact)
    print(f"{h:7.0e}{forward:16.3e}{central:16.3e}")
