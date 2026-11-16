"""Chart data: the phase of bin 32 of a 1010 Hz tone over 30 frames, as the STFT has it and as
random phase replaces it (as in s01 and s04)."""
from pathlib import Path

import numpy as np
from lab import audio

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
x = 0.5 * np.sin(2 * np.pi * 1010 * np.arange(audio.SR) / audio.SR)
spec = audio.stft(x)
rng = np.random.default_rng(0)
random = np.angle(np.exp(2j * np.pi * rng.random(spec.shape)))
with open(OUT / "phase.csv", "w", encoding="utf8") as f:
    f.write("frame,true,random\n")
    for t in range(10, 40):
        f.write(f"{t},{np.angle(spec[32, t]):.4f},{random[32, t]:.4f}\n")
