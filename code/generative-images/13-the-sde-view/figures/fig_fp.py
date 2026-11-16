"""The OU process from the two-mode line: the Fokker-Planck solution on the grid and the
histogram of 100,000 Euler-Maruyama particles at t = 0.1, 0.5 and 2 (as in s04)."""
import csv

import torch
from _common import OUT
from s02_sde import euler_maruyama, ou_diffusion, ou_drift
from s04_fokker_planck import MIX, X, density, fokker_planck

gen, p = torch.Generator().manual_seed(0), density(MIX)
x = MIX.sample(100000, gen)[:, 0].double()
grid, hist, edges = [], [], torch.linspace(-4, 4, 81, dtype=torch.float64)
for t0, t1 in ((0.0, 0.1), (0.1, 0.5), (0.5, 2.0)):
    p = fokker_planck(p, t1 - t0, 1e-4)
    x, _ = euler_maruyama(ou_drift, ou_diffusion, x, t0, t1, round((t1 - t0) * 1000), gen)
    grid.append(p.clone())
    hist.append(torch.histc(x, 80, -4, 4) / len(x) / 0.1)
with open(OUT / "fp.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "p1", "p5", "p20"])
    for i in range(100, 501, 2):
        w.writerow([f"{float(X[i]):.2f}"] + [f"{float(q[i]):.5f}" for q in grid])
with open(OUT / "fp_hist.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "h1", "h5", "h20"])
    for i in range(80):
        w.writerow([f"{float(edges[i]) + 0.05:.2f}"] + [f"{float(h[i]):.5f}" for h in hist])
print("written")
