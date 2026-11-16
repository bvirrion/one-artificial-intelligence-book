"""Tones of 0 to 8 kHz sampled at 8 kHz: the frequency heard is the strongest one in the
samples' spectrum."""
import numpy as np

sr = 8000
t = np.arange(sr) / sr  # one second, so the spectrum's bins are 1 Hz apart
print("  true Hz   heard Hz   folded by formula")
for f in range(0, 8001, 1000):
    x = np.cos(2 * np.pi * f * t)
    spectrum = np.abs(np.fft.rfft(x))
    heard = int(np.argmax(spectrum))  # bin k is k Hz
    formula = abs(f - sr * round(f / sr))
    print(f"{f:9d}  {heard:9d}  {formula:9d}")
