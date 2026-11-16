"""Chart data: 10 ms of a 440 Hz tone, its samples at 800 Hz, and the 360 Hz tone through
them."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
t = np.arange(0, 10.001, 0.02)  # ms
with open(OUT / "undersample.csv", "w", encoding="utf8") as f:
    f.write("ms,tone,alias\n")
    for ms in t:
        s = ms / 1000
        tone, alias = np.sin(2 * np.pi * 440 * s), -np.sin(2 * np.pi * 360 * s)
        f.write(f"{ms:.2f},{tone:.4f},{alias:.4f}\n")
with open(OUT / "samples800.csv", "w", encoding="utf8") as f:
    f.write("ms,value\n")
    for n in range(9):
        f.write(f"{n * 1.25:.2f},{np.sin(2 * np.pi * 440 * n / 800):.4f}\n")
