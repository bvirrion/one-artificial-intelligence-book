"""Exercise 4: tones at 1000 and 1020 Hz in a 25 ms Hann window, transformed with 400, 4096 and
16384 points: zero-padding adds bins between bins, but does it separate the tones? Peaks are
counted as in s07: within 6 dB of the top, each 3 dB above the dip."""
import numpy as np
from lab import audio
from scipy.signal import find_peaks

sr, win = 16000, 400
t = np.arange(win) / sr
x = (np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 1020 * t)) * audio.hann(win, win)
long_t = np.arange(4000) / sr
y = (np.sin(2 * np.pi * 1000 * long_t) + np.sin(2 * np.pi * 1020 * long_t)) * audio.hann(4000, 4000)
for name, signal, n in (("25 ms", x, 400), ("25 ms", x, 4096), ("25 ms", x, 16384),
                        ("250 ms", y, 4096), ("250 ms", y, 16384)):
    spectrum = 20 * np.log10(np.abs(np.fft.rfft(signal, n)) + 1e-12)
    f = np.arange(len(spectrum)) * sr / n
    band = (f > 900) & (f < 1120)
    peaks, _ = find_peaks(spectrum[band], prominence=3, height=spectrum[band].max() - 6)
    print(f"{name:>6} window, {n:5d}-point FFT: bins {sr / n:6.2f} Hz apart, "
          f"peaks near 1 kHz at {', '.join(f'{v:.0f}' for v in f[band][peaks])} Hz")
