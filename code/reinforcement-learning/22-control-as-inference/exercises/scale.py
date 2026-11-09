"""Exercise 2: rewards times c and temperature times c give the same policy."""
import numpy as np
from _load import load

ns = load("s05_underflow.py")
P, R, start, goal = ns["grid"]()
base = ns["soft_vi"](P, R, 6, 0.3)
for c in (0.1, 10.0, 1000.0):
    scaled = ns["soft_vi"](P, c * R, 6, c * 0.3)
    gap = max(np.abs(a - b).max() for a, b in zip(base[1], scaled[1], strict=True))
    print(f"c = {c:6.1f}: largest policy difference {gap:.1e}; V scaled by c: {np.allclose(scaled[0], c * base[0])}")
