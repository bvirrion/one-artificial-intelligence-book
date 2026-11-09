"""A second derivative by differences, at many h."""
import math


def second(f, x, h):
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


exact = -math.sin(1.0)
print("exact:", exact)
for h in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
    value = second(math.sin, 1.0, h)
    print(f"h = {h:.0e}: {value:>18.10f}  error {abs(value - exact):.1e}")
