"""1,000 samples of the ring flow by Euler at 100, 20 and 5 calls, from the same noise."""
import csv

import torch
from _common import OUT
from s04_cfm import trained
from s07_sample import sample

model, _ = trained()
noise = torch.randn(1000, 2, generator=torch.Generator().manual_seed(1))
xs = {c: sample(model, noise, c) for c in (100, 20, 5)}
with open(OUT / "samples.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x100", "y100", "x20", "y20", "x5", "y5"])
    for i in range(1000):
        w.writerow([f"{v:.4f}" for c in (100, 20, 5) for v in xs[c][i]])
print("written")
