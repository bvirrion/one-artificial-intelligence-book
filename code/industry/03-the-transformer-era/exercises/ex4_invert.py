"""Exercise 4: invert exact match on k digits to the per-digit accuracy it implies under
independence, p = em ** (1 / k), for the eight-digit row."""
from common import step

s = step("s04_exact.py")
right = s["answers"]()
em = s["exact"](right, 8)
digits = right.mean(axis=(1, 2))
for size, e, d in zip(s["SIZES"], em, digits, strict=True):
    implied = f"{e ** (1 / 8):6.1%}" if e > 0 else "   n/a"
    print(f"size {size}: exact {e:6.1%}  implied per digit {implied}  measured {d:6.1%}")
