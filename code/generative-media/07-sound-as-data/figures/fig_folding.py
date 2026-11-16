"""Chart data: the frequency heard against the true frequency at a sample rate of 8 kHz,
measured as the strongest bin of one second of samples (as in s04)."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
sr = 8000
t = np.arange(sr) / sr
with open(OUT / "folding.csv", "w", encoding="utf8") as f:
    f.write("true,heard\n")
    for true in range(0, 16001, 250):
        heard = int(np.argmax(np.abs(np.fft.rfft(np.cos(2 * np.pi * true * t)))))
        f.write(f"{true},{heard}\n")
