"""Twelve starts on [-2.5, 2.5] run back from t = 1 to 0 by the reverse SDE and by the
probability flow ODE with the exact score, 1000 steps, kept every 10 steps (as in s09)."""
import csv

import torch
from _common import OUT
from s02_sde import euler_maruyama
from s05_vp_ve import vp_diffusion
from s06_reverse import reverse_drift
from s08_pf_ode import no_noise, ode_drift

x1 = torch.linspace(-2.5, 2.5, 12, dtype=torch.float64)
keep = tuple(range(0, 1001, 10))
paths = {}
for name, drift, g in (("sde", reverse_drift, vp_diffusion), ("ode", ode_drift, no_noise)):
    gen = torch.Generator().manual_seed(2)
    _, seen = euler_maruyama(drift, g, x1, 1.0, 0.0, 1000, gen, keep)
    paths[name] = [x1] + [seen[k] for k in keep[1:]]
with open(OUT / "paths.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t"] + [f"{n}{i}" for n in ("sde", "ode") for i in range(12)])
    for j, k in enumerate(keep):
        row = [f"{1 - k / 1000:.2f}"]
        for n in ("sde", "ode"):
            row += [f"{float(v):.4f}" for v in paths[n][j]]
        w.writerow(row)
print("written")
