"""Chart data: the spectrum, 0 to 4 kHz, of the 1 kHz + 6 kHz signal brought to 8 kHz by
keeping every other sample and by filtering first (as in s05 and s06)."""
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
sr = 16000
t = np.arange(sr) / sr
x = 0.5 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 6000 * t)
naive = x[::2]
filtered = signal.lfilter(signal.firwin(101, 3600, fs=sr), 1.0, x)[::2]


def db(s):
    return 20 * np.log10(np.abs(np.fft.rfft(s * np.hanning(len(s)))) / (len(s) / 4) + 1e-7)


a, b = db(naive), db(filtered)
with open(OUT / "spectra.csv", "w", encoding="utf8") as f:
    f.write("hz,naive,filtered\n")
    for hz in range(0, 4001, 10):
        f.write(f"{hz},{a[hz]:.2f},{b[hz]:.2f}\n")
