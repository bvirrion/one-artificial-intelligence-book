"""Exercise 8: from agreement to accuracy. Two independent raters of a binary choice, each right
with probability p, agree with probability p^2 + (1 - p)^2; invert for p, then take majorities."""
from math import sqrt

from common import step

s = step("s05_quality.py")
for name, agree in (("training labelers", 0.726), ("held-out labelers", 0.773)):
    p = (1 + sqrt(2 * agree - 1)) / 2
    print(f"{name}: agreement {agree:.1%} -> p = {p:.3f}; majority of 3 right {s['majority_right'](3, p):.3f},"
          f" of 5 {s['majority_right'](5, p):.3f}")
