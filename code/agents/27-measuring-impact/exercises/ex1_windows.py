"""Exercise 1: the before-after change with windows of 2, 4 and 8 weeks, this year with the
assistant and last year without it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import LAUNCH, desk  # noqa: E402

per_week = desk()[0].sum(0)
for weeks in (2, 4, 8):
    change = [per_week[s:s + weeks].sum() / per_week[s - weeks:s].sum() - 1
              for s in (LAUNCH, LAUNCH - 52)]
    print(f"{weeks:2} weeks each side: this year {change[0]:+.3f}, last {change[1]:+.3f}")
