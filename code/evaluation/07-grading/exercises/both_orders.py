"""Exercise 7: three ways to use the pairwise judge on 1,000 held-out pairs: one order, the
conservative rule (a win only if both orders agree), and the mean of the two orders."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from judges import judge, pairs  # noqa: E402

test = pairs(1000, seed=22, first=0.5)
ask, words = judge("pair"), [w for w, *_ in test]
ab = np.array(ask(words, [a + "|" + b for _, a, b, _ in test]))
ba = np.array(ask(words, [b + "|" + a for _, a, b, _ in test]))
label = np.array([y for *_, y in test], dtype=bool)
one = ab > 0.5
both = (ab > 0.5) & (ba < 0.5) | (ab < 0.5) & (ba > 0.5)
mean = (ab + 1 - ba) / 2 > 0.5
print(f"one order      right {(one == label).mean():.3f}  undecided 0.000")
print(f"both orders    right {(one[both] == label[both]).mean():.3f} of decided"
      f"  undecided {1 - both.mean():.3f}  right overall {(both & (one == label)).mean():.3f}")
print(f"mean of orders right {(mean == label).mean():.3f}  undecided 0.000")
