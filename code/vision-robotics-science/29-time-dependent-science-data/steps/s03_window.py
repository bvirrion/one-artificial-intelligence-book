"""The spectral window: the periodogram of the sampling times alone, as if every reading were
1. Its peaks are the rhythms of the schedule, which every periodogram of these times will
carry."""
import numpy as np
import stars

t, _ = stars.observe(np.random.default_rng(29))
freqs = np.linspace(0.05, 3.05, 60000)
window = np.abs(np.exp(2j * np.pi * np.outer(freqs, t)).sum(1)) ** 2 / len(t) ** 2
for i in stars.peaks(freqs, window, 4, apart=0.05):
    print(f"frequency {freqs[i]:.4f} per day (period {1 / freqs[i]:7.3f} days): window "
          f"{window[i]:.2f}")
