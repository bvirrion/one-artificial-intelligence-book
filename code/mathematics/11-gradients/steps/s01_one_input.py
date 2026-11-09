"""One input at a time: hold the other still, and nudge."""
import math


def f(x, y):
    return x * x * y + math.sin(y)


x, y, h = 1.0, 2.0, 1e-5
print("slope in x, y held at 2:", (f(x + h, y) - f(x - h, y)) / (2 * h))
print("slope in y, x held at 1:", (f(x, y + h) - f(x, y - h)) / (2 * h))
