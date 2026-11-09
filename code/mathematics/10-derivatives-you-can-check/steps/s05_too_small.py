"""A nudge smaller than the gap between floats: no nudge at all."""
import math

x = 1.0
for h in (1e-13, 1e-15, 1e-16, 1e-20):
    slope = (math.sin(x + h) - math.sin(x - h)) / (2 * h)
    print(f"h = {h:.0e}: x + h == x? {x + h == x!s:5}  slope {slope:.6f}")
print("exact:", round(math.cos(1.0), 6))
print("machine epsilon:", 2.0 ** -52)
