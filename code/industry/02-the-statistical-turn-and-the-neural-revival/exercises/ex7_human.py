"""Exercise 7: one annotator's error of 5.1 % on 1,500 test images, with a 95 % interval, against
each year's winning error on 100,000."""
import math

from common import step

p, n = 0.051, 1500
half = 1.96 * math.sqrt(p * (1 - p) / n)
print(f"human: {p:.1%} on {n} images, 95% interval {p - half:.2%} to {p + half:.2%}")
s = step("s05_fixed.py")
for year, err in s["winners"](s["rows"]).items():
    side = "below the interval" if err < p - half else "above" if err > p + half else "inside"
    print(f"{year}: {err:.2%} {side}")
