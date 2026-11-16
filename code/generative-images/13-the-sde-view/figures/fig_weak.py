"""The weak error of Euler-Maruyama in E[x(1)^2] for the OU process: the chain's own error
(no sampling) for dt = 1/2 to 1/1024, and the simulated one on 10^6 paths (as in s03)."""
import csv

import torch
from _common import OUT
from s02_sde import euler_maruyama, ou_diffusion, ou_drift
from s03_step_size import EXACT, em_bias

gen = torch.Generator().manual_seed(0)
with open(OUT / "weak.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dt", "chain", "simulated"])
    for n in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        sim = "nan"
        if n <= 256:
            x0 = torch.full((1000000,), 2.0, dtype=torch.float64)
            x, _ = euler_maruyama(ou_drift, ou_diffusion, x0, 0.0, 1.0, n, gen)
            sim = f"{abs(float((x ** 2).mean()) - EXACT):.6f}"
        w.writerow([f"{1 / n:.6f}", f"{abs(em_bias(n)):.6f}", sim])
print("written")
