"""The mel scale, and the 40 triangular filters that sample the spectrum evenly on it."""
import numpy as np
from lab import audio

for f in (0, 250, 500, 1000, 2000, 4000, 8000):
    print(f"{f:5d} Hz = {float(audio.hz_to_mel(f)):7.1f} mel")

bank = audio.mel_filterbank()  # (40 filters, 257 bins)
freqs = np.arange(bank.shape[1]) * audio.SR / audio.N_FFT
print(f"filterbank {bank.shape}: 42 points evenly spaced in mel from 0 to "
      f"{float(audio.hz_to_mel(audio.SR / 2)):.1f}")
edges = audio.mel_to_hz(np.linspace(0, float(audio.hz_to_mel(audio.SR / 2)), 42))
print("filter   from - centre - to (Hz)    width (Hz)   bins it touches")
for i in (0, 1, 9, 19, 29, 39):
    low, centre, high = edges[i:i + 3]
    touched = int((bank[i] > 0).sum())
    print(f"{i + 1:6d}   {low:5.0f} - {centre:5.0f} - {high:5.0f}"
          f"   {high - low:9.0f}   {touched:9d}")
