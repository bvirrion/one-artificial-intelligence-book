"""Exercise 5: raters who are not independent. With probability c the k raters all follow one
shared reading (right with probability p); otherwise they rate independently."""
from common import step

s = step("s05_quality.py")
p = 0.75
for c in (0.0, 0.1, 0.3):
    row = [c * p + (1 - c) * s["majority_right"](k, p) for k in (1, 3, 7, 21)]
    print(f"c = {c}: " + ", ".join(f"k={k} {a:.3f}" for k, a in zip((1, 3, 7, 21), row, strict=True))
          + f"; ceiling {1 - c * (1 - p):.3f}")
