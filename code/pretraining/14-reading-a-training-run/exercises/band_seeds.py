"""Exercise 7: how often a healthy run leaves the band of n other healthy runs, against 2 / (n + 1)."""
import numpy as np
from _g2 import run
from lab.runlog import ema

SEEDS = range(1, 11)
smooth = np.array([ema(run(f"band_seed{s}", seed=s, steps=600)["loss"], 0.99)[100:] for s in SEEDS])
print("n   share of updates outside the band of n others   2 / (n + 1)")
for n in (2, 3, 5, 9):
    shares = []
    for i in range(len(SEEDS)):
        others = np.delete(smooth, i, axis=0)[:n]
        shares.append(((smooth[i] < others.min(0)) | (smooth[i] > others.max(0))).mean())
    print(f"{n:<4}{np.mean(shares):40.3f}{2 / (n + 1):18.3f}")
