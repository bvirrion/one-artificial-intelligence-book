"""Weekend problem: the reverse SDE and the probability flow ODE with the exact score, on the
line, with 5 to 1000 Euler steps: left share and L1 distance to the true density."""
from functools import partial

import _path  # noqa: F401
import torch
from s02_sde import euler_maruyama
from s05_vp_ve import vp_diffusion
from s06_reverse import exact_score, report, reverse_drift
from s08_pf_ode import no_noise, ode_drift

SAMPLERS = (("SDE", reverse_drift, vp_diffusion), ("ODE", ode_drift, no_noise))
for n in (5, 10, 20, 50, 100, 200, 500, 1000):
    for name, drift, g in SAMPLERS:
        gen = torch.Generator().manual_seed(1)
        x1 = torch.randn(100000, generator=gen, dtype=torch.float64)
        x, _ = euler_maruyama(partial(drift, score=exact_score), g, x1, 1.0, 0.0, n, gen)
        print(f"{name}, {n:4d} steps: {report(x)}")
