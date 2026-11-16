"""Where a tone lands: on a bin, and between two bins. Bins are f_s / n apart."""
import numpy as np

sr, n = 16000, 400  # 25 ms
t = np.arange(n) / sr
print(f"{n} samples at {sr} Hz: bins every {sr / n:.0f} Hz,"
      f" {n // 2 + 1} of them up to {sr // 2} Hz")
for f in (1000, 1020):
    power = np.abs(np.fft.rfft(np.sin(2 * np.pi * f * t))) ** 2
    share = power / power.sum()
    top = np.argsort(share)[::-1][:3]
    shown = ", ".join(f"{b * sr / n:.0f} Hz {100 * share[b]:5.1f}%" for b in sorted(top))
    print(f"{f} Hz in bins of {shown}; elsewhere {100 * (1 - share[top].sum()):.1f}%")
