"""Chart data: the 40 mel filters of lab.audio over the 257 frequencies of a 512-point FFT."""
from pathlib import Path

import numpy as np
from lab import audio

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
bank = audio.mel_filterbank()
freqs = np.arange(bank.shape[1]) * audio.SR / audio.N_FFT
with open(OUT / "filters.csv", "w", encoding="utf8") as f:
    f.write("hz," + ",".join(f"m{i + 1}" for i in range(len(bank))) + "\n")
    for j, hz in enumerate(freqs):
        f.write(f"{hz:.2f}," + ",".join(f"{v:.4f}" for v in bank[:, j]) + "\n")
