"""Chart data: the measured SNR of a full-scale 997 Hz sine requantised to 1 to 16 bits, and
the 6.02 b + 1.76 dB line (as in s07)."""
from pathlib import Path

import numpy as np
from lab import audio

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
sr = 16000
x = np.sin(2 * np.pi * 997 * np.arange(sr) / sr)
with open(OUT / "snr.csv", "w", encoding="utf8") as f:
    f.write("bits,measured,formula\n")
    for bits in range(1, 17):
        step = 2 / 2**bits
        y = np.clip(np.round(x / step) * step, -1, 1 - step)
        f.write(f"{bits},{audio.snr_db(x, y):.3f},{6.02 * bits + 1.76:.2f}\n")
