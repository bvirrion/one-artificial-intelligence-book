"""Exercise 5: a click placed anywhere between two frame centres; the largest frame energy it
gives, against the largest over all placements, for a 25 ms Hann window and three hops."""
import numpy as np
from lab import audio

win = 400
for hop in (100, 160, 200, 400):
    worst = []
    for offset in range(0, hop, 4):
        x = np.zeros(8000)
        x[4000 + offset] = 1.0
        energy = (np.abs(audio.stft(x, 512, win, hop)) ** 2).sum(axis=0)
        worst.append(energy.max())
    worst = np.array(worst)
    kept = "nothing" if worst.min() == 0 else f"{10 * np.log10(worst.min() / worst.max()):.1f} dB"
    print(f"hop {hop:3d} ({100 * (1 - hop / win):3.0f}% overlap): the weakest placement keeps "
          f"{kept} against the strongest")
