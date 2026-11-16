"""Exercise: the same star read at any hour, as a satellite might, instead of near the same
hour each night. The window at 1 per day, and the three strongest periods."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import stars  # noqa: E402

rng = np.random.default_rng(29)
t = np.sort(stars.schedule(rng) + rng.uniform(-0.1, 0.9, 80))
y = stars.brightness(t, 3.7) + 0.03 * rng.standard_normal(80)
freqs = np.linspace(0.05, 3.05, 60000)
window = np.abs(np.exp(2j * np.pi * np.outer(freqs, t)).sum(1)) ** 2 / len(t) ** 2
print(f"window at 1 per day: {window[np.argmin(abs(freqs - 1))]:.2f}")
power = stars.lomb_scargle(t, y, freqs)
for i in stars.peaks(freqs, power, 3):
    print(f"period {1 / freqs[i]:6.3f} days: explains {power[i]:.0%}")
