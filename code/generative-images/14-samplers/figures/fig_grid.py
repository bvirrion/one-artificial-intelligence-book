"""Each Euler step's local error along the evenly spaced and the rho = 7 grids, 20 steps, on
the ring (as in s06), with the noise level where each step starts."""
import csv

import torch
from _common import OUT
from s01_baseline import trained
from s05_euler_heun import karras_grid
from s06_time_grid import local_errors, uniform_t_grid

model, x = trained(), torch.randn(1000, 2, generator=torch.Generator().manual_seed(1))
grids = {"uniform": uniform_t_grid(20), "rho": karras_grid(20)}
errors = {k: local_errors(model, x, g) for k, g in grids.items()}
with open(OUT / "grid.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "sigma_uniform", "err_uniform", "sigma_rho", "err_rho"])
    for i in range(20):
        w.writerow([i + 1, f"{grids['uniform'][i]:.4f}", f"{errors['uniform'][i]:.5f}",
                    f"{grids['rho'][i]:.4f}", f"{errors['rho'][i]:.5f}"])
print("written")
