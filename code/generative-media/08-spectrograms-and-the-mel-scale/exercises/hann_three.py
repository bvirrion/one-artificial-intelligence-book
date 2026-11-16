"""Exercise 7: the Hann window's spectrum is three rectangle spectra, at k - 1, k and k + 1,
weighted -1/4, 1/2, -1/4; and its side lobes fall 18 dB an octave, the rectangle's 6."""
import numpy as np
from lab import audio

n, pad = 400, 16
m = pad * n
rect = np.fft.fft(np.ones(n), m)
hann = np.fft.fft(audio.hann(n, n), m)
three = 0.5 * rect - 0.25 * np.roll(rect, pad) - 0.25 * np.roll(rect, -pad)
print(f"largest |Hann - (rect/2 - shifted rects/4)|: {np.abs(hann - three).max():.1e}")
for name, g in (("rectangle", rect), ("Hann", hann)):
    db = 20 * np.log10(np.abs(g[:m // 2]) / np.abs(g[0]) + 1e-300)
    lobes = [db[int((k - 0.5) * pad):int((k + 0.5) * pad)].max() for k in (5.5, 11.5, 23.5, 47.5)]
    print(f"{name:>9}: side lobe peaks near bins 5.5, 11.5, 23.5, 47.5:",
          " ".join(f"{v:6.1f}" for v in lobes), "dB")
