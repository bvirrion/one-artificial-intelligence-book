"""The readings in order, as if evenly spaced: for each frequency in cycles per reading, the
share of the variance a sine at that frequency explains. What period does the best give?"""
import numpy as np
import stars

t, y = stars.observe(np.random.default_rng(29))
freqs = np.linspace(0.01, 0.5, 5000)
power = stars.lomb_scargle(np.arange(len(y), dtype=float), y, freqs)
for i in stars.peaks(freqs, power, 3):
    days = np.diff(t).mean() / freqs[i]
    print(f"period {1 / freqs[i]:5.2f} readings ({days:5.2f} days at the mean gap): explains "
          f"{power[i]:.0%}")
