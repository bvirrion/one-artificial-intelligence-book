"""Keep shrinking h: the error falls, then climbs again."""
import math


def forward_diff(f, x, h):
    return (f(x + h) - f(x)) / h


def central_diff(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


x, exact = 1.0, math.cos(1.0)
print(f"{'h':>7}{'forward error':>16}{'central error':>16}")
for power in range(1, 15):
    h = 10.0 ** -power
    forward = abs(forward_diff(math.sin, x, h) - exact)
    central = abs(central_diff(math.sin, x, h) - exact)
    print(f"{h:7.0e}{forward:16.3e}{central:16.3e}")
