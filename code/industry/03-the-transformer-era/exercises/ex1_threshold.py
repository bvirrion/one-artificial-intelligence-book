"""Exercise 1: the first size whose exact match on k digits passes 10, 50 and 90 per cent."""
import numpy as np
from common import step

s = step("s04_exact.py")
right = s["answers"]()
print(" k   >10%  >50%  >90%")
for k in range(1, 9):
    em = s["exact"](right, k)
    first = [int(s["SIZES"][np.argmax(em > c)]) if (em > c).any() else None for c in (0.1, 0.5, 0.9)]
    print(f"{k:2}  " + "  ".join(f"{f!s:>4}" for f in first))
