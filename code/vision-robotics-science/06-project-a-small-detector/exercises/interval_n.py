"""Exercise 3: the width of the bootstrap interval of the grey slice's mAP for the first
detector, on its first 50, 100, 200, 400 and 800 scenes; width times the square root of n."""
import _load  # noqa: F401
import numpy as np
from smalldet import detect, slice_ap, test_set, trained

test = test_set()
grey = [s for s in test if s.slice["colour"] == "grey"]
found = detect(trained(), grey)
for n in (50, 100, 200, 400, 800):
    ap, (lo, hi) = slice_ap(found[:n], grey[:n], boots=200)
    print(f"{n:3d} scenes: mAP {ap:.3f} ({lo:.3f} to {hi:.3f}), width {hi - lo:.3f},"
          f" width x sqrt(n) {(hi - lo) * np.sqrt(n):.2f}")
