"""Chart data: the spectrum of a 400-sample rectangular and Hann window, finely sampled, in dB
against its peak, from 0 to 20 bins (as in s04)."""
from pathlib import Path

import numpy as np
from lab import audio

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
n, pad = 400, 32
gains = []
for w in (np.ones(n), audio.hann(n, n)):
    g = np.abs(np.fft.rfft(w, pad * n))
    gains.append(np.maximum(20 * np.log10(g / g[0] + 1e-12), -100))
with open(OUT / "window.csv", "w", encoding="utf8") as f:
    f.write("bin,rectangular,hann\n")
    for i in range(20 * pad + 1):
        f.write(f"{i / pad:.4f},{gains[0][i]:.2f},{gains[1][i]:.2f}\n")
