"""Exercise 5: how a difficulty shared by a problem's digits changes the exact-match curve on
eight digits: its values, and its largest rise between two neighbouring sizes."""
import numpy as np
from common import step

s = step("s05_metric.py")
for spread in (0.0, 0.5, 1.5, 3.0):
    em = s["exact"](s["answers"](spread=spread), 8)
    rise = np.diff(em)
    print(f"spread {spread}: " + " ".join(f"{e:5.1%}" for e in em)
          + f"   largest rise {rise.max():5.1%} (size {int(s['SIZES'][rise.argmax() + 1])})")
