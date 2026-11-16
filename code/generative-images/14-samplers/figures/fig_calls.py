"""Sliced Wasserstein on the ring against network calls for the four samplers of s08, from 5
to 999 calls, and the floor of true samples."""
import csv

import torch
from _common import OUT
from lab.genmetrics import sliced_wasserstein
from s01_baseline import RING, trained
from s08_crossing import SAMPLERS, run

model, truth = trained(), RING.sample(4000, torch.Generator().manual_seed(99))
rows = []
for calls in (5, 11, 21, 51, 101, 201, 501, 999):
    row = [calls]
    for name in SAMPLERS:
        noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
        x = run(name, model, noise, calls)
        row.append(f"{sliced_wasserstein(x, truth, torch.Generator().manual_seed(7)):.4f}")
    rows.append(row)
floor = sliced_wasserstein(RING.sample(4000, torch.Generator().manual_seed(2)), truth,
                           torch.Generator().manual_seed(7))
with open(OUT / "calls.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["calls", "ancestral", "ddim", "euler", "heun", "floor"])
    for row in rows:
        w.writerow(row + [f"{floor:.4f}"])
print("written")
