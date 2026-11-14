"""Exercise 8: a family whose per-digit accuracy really jumps, from 0.30 to 0.90 between sizes 4
and 5, against the smooth family; both scored per digit and by exact match on eight digits."""
import numpy as np
from common import step

s = step("s04_exact.py")
rng = np.random.default_rng(0)
p_jump = np.where(s["SIZES"] <= 4, 0.30, 0.90) + 0.01 * s["SIZES"]
jump = rng.random((8, s["N"], 8)) < p_jump[:, None, None]
smooth = s["answers"]()
for name, right in (("smooth", smooth), ("jump", jump)):
    print(f"{name:6} per digit: " + " ".join(f"{a:5.1%}" for a in right.mean(axis=(1, 2))))
    print(f"{name:6} exact k=8: " + " ".join(f"{a:5.1%}" for a in s["exact"](right, 8)))
for name, right in (("smooth", smooth), ("jump", jump)):
    em = s["exact"](right, 8)[[3, 4, 5, 6, 7]]
    print(f"{name:6} implied per digit at sizes 4-8: " + " ".join(f"{e ** (1 / 8):5.1%}" for e in em))
