"""Exercise 5: how many users each metric of the test needs, from the spread of the
per-user values in the test itself, to detect a given effect with 80 % power at 5 %."""
import numpy as np
from kit import run_test

s, a, _, _, _ = run_test()
Z = 1.96 + 0.84  # two-sided 5 %, 80 % power
users = a.size
for name, y, effect in (("problems solved per user", s["solved"], 0.05),
                        ("conversations per user", s["conversations"], 0.10)):
    sd = np.std(y, ddof=1)
    need = 2 * 2 * (Z * sd / effect) ** 2  # two arms of equal size
    print(f"{name}: sd {sd:.2f}; to detect {effect:+.2f}: {need:,.0f} users "
          f"({need / users:.1f} times this test)")
solved, n = s["solved"], s["conversations"]
keep = n > 0
r = solved[keep].sum() / n[keep].sum()
v = np.var(solved[keep] - r * n[keep], ddof=1) / n[keep].mean() ** 2
for effect in (0.01, 0.005):
    need = 2 * 2 * Z**2 * v / effect**2 / keep.mean()
    print(f"share of conversations solved (delta method): to detect {effect:+.3f}: "
          f"{need:,.0f} users ({need / users:.2f} times this test)")
