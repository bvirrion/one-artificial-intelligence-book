"""40 paths of the flow and of the second reflow from the same noise points, by 100 Euler
steps, every fifth point kept."""
import csv

import torch
from _common import OUT
from lab.flowmatch import ode_sample
from s01_one_step import flow
from s04_reflow import reflow

noise = torch.randn(40, 2, generator=torch.Generator().manual_seed(4))
paths = {}
for key, model in (("f", flow()), ("r", reflow(2))):
    _, path = ode_sample(model, None, None, 100, x_init=noise, return_path=True)
    paths[key] = path[::5]
with open(OUT / "paths.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([f"{k}{a}{i}" for i in range(40) for k in "fr" for a in "xy"])
    for p in range(21):
        w.writerow([f"{v:.4f}" for i in range(40) for k in "fr" for v in paths[k][p][i]])
print("written")
