"""Final histograms on the line: the reverse SDE and the ODE with the exact score (1000 steps,
100,000 points, as in s08), against the true density."""
import csv

import torch
from _common import OUT
from s02_sde import euler_maruyama
from s04_fokker_planck import MIX
from s05_vp_ve import vp_diffusion
from s06_reverse import reverse_drift
from s08_pf_ode import no_noise, ode_drift

x1 = torch.randn(100000, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
hist = []
for drift, g in ((reverse_drift, vp_diffusion), (ode_drift, no_noise)):
    x, _ = euler_maruyama(drift, g, x1, 1.0, 0.0, 1000, torch.Generator().manual_seed(2))
    hist.append(torch.histc(x, 60, -3, 3) / len(x) / 0.1)
centres = torch.linspace(-2.95, 2.95, 60, dtype=torch.float64)
truth = MIX.log_density(centres[:, None]).exp()
with open(OUT / "hist.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "sde", "ode", "truth"])
    for i in range(60):
        w.writerow([f"{float(centres[i]):.2f}", f"{float(hist[0][i]):.5f}",
                    f"{float(hist[1][i]):.5f}", f"{float(truth[i]):.5f}"])
print("written")
