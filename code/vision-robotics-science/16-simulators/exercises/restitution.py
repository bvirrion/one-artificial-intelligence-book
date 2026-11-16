"""Exercise 5: restitution against the contact damper, for the floor of s03 (k = 10,000
N/m, 1 kg, 0.1 ms steps). The damper that gives a restitution of 0.5, by bisection, and the
damping ratio the linear half-cycle formula would have asked for."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_drop import drop, first_bounce  # noqa: E402

K = 1e4


def restitution(c):
    return np.sqrt(first_bounce(drop(K, c=c, dt=1e-4)))


lo, hi = 0.0, 200.0
for _ in range(30):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if restitution(mid) > 0.5 else (lo, mid)
c = (lo + hi) / 2
zeta = c / (2 * np.sqrt(K))
target = np.log(2) / np.sqrt(np.pi**2 + np.log(2) ** 2)      # exp(-pi z / sqrt(1 - z^2)) = 0.5
print(f"restitution 0.5 at c = {c:.1f} N s/m, damping ratio {zeta:.3f}; "
      f"the linear formula wants {target:.3f} (c = {target * 2 * np.sqrt(K):.1f})")
