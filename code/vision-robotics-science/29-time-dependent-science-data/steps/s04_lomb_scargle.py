"""The Lomb-Scargle periodogram: a sine fitted at each frequency to the readings at their
true times. The three strongest periods, and the alias rule f_true - k f_window checked."""
import numpy as np
import stars

t, y = stars.observe(np.random.default_rng(29))
freqs = np.linspace(0.02, 3, 30000)
power = stars.lomb_scargle(t, y, freqs)
for i in stars.peaks(freqs, power, 3):
    print(f"period {1 / freqs[i]:6.3f} days (frequency {freqs[i]:.4f}): explains "
          f"{power[i]:.0%}")
f = 1 / 3.7
print("aliases predicted at |f - k| for k = 1, 2:", f"{abs(f - 1):.4f}, {abs(f - 2):.4f}",
      "and f + k:", f"{f + 1:.4f}, {f + 2:.4f}")
