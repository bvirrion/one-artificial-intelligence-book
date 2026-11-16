"""Exercise 8: where a barrel model folds back, and what Newton's method does past it."""
import math

k1 = -0.3
fold = 1 / math.sqrt(-3 * k1)
top = fold * (1 + k1 * fold**2)
print(f"k1 = {k1}: d r_d / d r = 1 + 3 k1 r^2 = 0 at r = {fold:.4f}, where r_d = {top:.4f}")
for f in (56.0, 28.0):
    corner = math.hypot(32, 32) / f
    print(f"f = {f:.0f} on 64 x 64: the image corner is at r = {corner:.4f}"
          f" ({'inside' if corner < fold else 'past'} the fold)")
for rd in (0.60, 0.70, 0.71):
    r = rd
    for _ in range(50):
        r -= (r * (1 + k1 * r**2) - rd) / (1 + 3 * k1 * r**2)
    print(f"undistort r_d = {rd:.2f}: Newton ends at r = {r:.4f},"
          f" which distorts to {r * (1 + k1 * r**2):.4f}")
