"""Left: 40 straight conditional paths from ring points to noise points. Right: the learned
flow's paths from the same 40 noise points back to t = 0, by 100 Euler steps."""
import csv

import torch
from _common import OUT
from s04_cfm import RING, trained

g = torch.Generator().manual_seed(4)
x0, noise = RING.sample(40, g), torch.randn(40, 2, generator=g)
model, _ = trained()
x, path = noise, [noise]
with torch.no_grad():
    for i in range(100):
        x = x - model(x, torch.full((40,), 1 - i / 100)) / 100
        path.append(x)
with open(OUT / "paths.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t"] + [f"{a}{i}" for i in range(40) for a in ("cx", "cy", "fx", "fy")])
    for k in range(101):
        t = 1 - k / 100
        cond = (1 - t) * x0 + t * noise
        w.writerow([f"{t:.2f}"] + [f"{v:.4f}" for i in range(40) for v in
                                   (cond[i, 0], cond[i, 1], path[k][i, 0], path[k][i, 1])])
print("written")
