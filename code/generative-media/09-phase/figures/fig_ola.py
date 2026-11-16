"""Chart data: the sum of shifted 400-sample Hann windows over 1,200 samples, for hops of 100,
160, 200 and 300 (as in s03)."""
from pathlib import Path

import numpy as np
from lab import audio

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
win, hops = 400, (100, 160, 200, 300)
w = audio.hann(win, win)
sums = []
for hop in hops:
    total = np.zeros(win * 8)
    for start in range(0, len(total) - win + 1, hop):
        total[start:start + win] += w
    sums.append(total[1200:2400] / (w.sum() / hop))  # divided by the average, as in s03
with open(OUT / "ola.csv", "w", encoding="utf8") as f:
    f.write("sample," + ",".join(f"h{h}" for h in hops) + "\n")
    for i in range(0, 1200, 4):
        f.write(f"{i}," + ",".join(f"{s[i]:.4f}" for s in sums) + "\n")
