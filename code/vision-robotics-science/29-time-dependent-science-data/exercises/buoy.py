"""Weekend problem: a buoy measures sea temperature, which carries the main lunar tide's
12.42-hour period, but reports only when its battery allows: once a day, in the afternoon,
on about two days in three, for 120 days. The alias rule against the periodogram."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import stars  # noqa: E402

rng = np.random.default_rng(12)
days = np.flatnonzero(rng.random(120) < 0.67)
t = days + (14 + rng.normal(0, 0.5, len(days))) / 24          # in days
f_tide = 24 / 12.42
y = 0.4 * np.sin(2 * np.pi * f_tide * t) + 0.1 * rng.standard_normal(len(t))
print(f"{len(t)} reports; tide frequency {f_tide:.4f} per day")
print("predicted aliases |f - k|:", ", ".join(f"{abs(f_tide - k):.4f}" for k in (1, 2, 3)))
freqs = np.linspace(0.02, 3, 30000)
power = stars.lomb_scargle(t, y, freqs)
for i in stars.peaks(freqs, power, 4):
    print(f"peak at {freqs[i]:.4f} per day (period {1 / freqs[i]:6.2f} days): "
          f"explains {power[i]:.0%}")
