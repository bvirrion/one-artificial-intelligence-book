"""Exercise 4: bootstrap intervals of the doubling time on three subsets of different sizes."""
from common import step

s = step("s06_selection.py")
boot = step("s05_trend.py")["bootstrap"]
for name in ("all models", "Epoch's frontier models", "3 largest each year"):
    sub = s["subsets"][name]
    lo, hi = boot(sub)
    print(f"{name:24} {len(sub):4}: {s['doubling_months'](sub):4.1f} months, 95% {lo:.1f} to {hi:.1f}")
