"""Exercise 4: the point judge's pass threshold, from 0.3 to 0.7: its score, its agreement
with the truth, and its two error rates, on the 1,000 replies of s01."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from describe import replies  # noqa: E402
from judges import judge  # noqa: E402

test = replies(1000, seed=2)
p = np.array(judge("point")([w for w, *_ in test], [r for _, r, _ in test]))
truth = np.array([g == 3 for *_, g in test])
print("truth 0.746")
for t in (0.3, 0.4, 0.5, 0.6, 0.7):
    j = p > t
    print(f"threshold {t}  score {j.mean():.3f}  agrees {(j == truth).mean():.3f}"
          f"  passes right {j[truth].mean():.3f}  fails wrong {(~j[~truth]).mean():.3f}")
