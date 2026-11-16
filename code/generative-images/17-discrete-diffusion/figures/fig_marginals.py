"""The distribution of a pixel of level 8 over 60 steps of uniform and of absorbing noise,
beta = 0.05: still level 8, another level, or the mask."""
import csv

import torch
from _common import OUT
from s01_matrix import MASK, absorbing, uniform

qu, qa = uniform(0.05), absorbing(0.05)
pu, pa = torch.zeros(17, dtype=torch.float64), torch.zeros(18, dtype=torch.float64)
pu[8] = pa[8] = 1.0
with open(OUT / "marginals.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "u_keep", "u_other", "a_keep", "a_mask"])
    for t in range(61):
        w.writerow([t] + [f"{float(v):.4f}" for v in (pu[8], 1 - pu[8], pa[8], pa[MASK])])
        pu, pa = pu @ qu, pa @ qa
print("written")
