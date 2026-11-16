"""Leakage: the rectangular window against the Hann window, alone and with a quiet tone."""
import numpy as np
from lab import audio

sr, n = 16000, 400
windows = {"rectangular": np.ones(n), "Hann": audio.hann(n, n)}


def highest_side_lobe(w, pad=64):
    """The window's spectrum, finely sampled; the largest value past the first null, in dB."""
    g = np.abs(np.fft.rfft(w, pad * len(w)))
    g = 20 * np.log10(g / g[0] + 1e-300)
    first_null = np.argmax(np.diff(g) > 0)  # where the main lobe stops falling
    return g[first_null:].max(), first_null / pad


for name, w in windows.items():
    lobe, width = highest_side_lobe(w)
    print(f"{name:>11}: main lobe to {width:.0f} bins, highest side lobe {lobe:6.1f} dB")

t = np.arange(n) / sr
x = np.sin(2 * np.pi * 1020 * t) + 1e-3 * np.sin(2 * np.pi * 2000 * t)  # 2 kHz: 60 dB down
print("level at 1800, 2000 and 2200 Hz, the quiet tone at 2000:")
for name, w in windows.items():
    level = 20 * np.log10(np.abs(np.fft.rfft(x * w)) / (w.sum() / 2))  # 0 dB: a unit sine
    print(f"{name:>11}:", " ".join(f"{level[b]:6.1f}" for b in (45, 50, 55)), "dB")
