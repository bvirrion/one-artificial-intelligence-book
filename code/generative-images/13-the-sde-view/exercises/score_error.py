"""Exercise 6: the reverse SDE and the ODE with a wrong score, on the line, 1000 steps: the
exact score times 1.2, and the exact score plus 0.5."""
from functools import partial

import _path  # noqa: F401
import torch
from s02_sde import euler_maruyama
from s05_vp_ve import vp_diffusion
from s06_reverse import exact_score, report, reverse_drift
from s08_pf_ode import no_noise, ode_drift


def scaled(x, t):
    return 1.2 * exact_score(x, t)


def shifted(x, t):
    return exact_score(x, t) + 0.5


SAMPLERS = (("SDE", reverse_drift, vp_diffusion), ("ODE", ode_drift, no_noise))
SCORES = (("exact     ", exact_score), ("times 1.2 ", scaled), ("plus 0.5  ", shifted))
for label, score in SCORES:
    for name, drift, g in SAMPLERS:
        gen = torch.Generator().manual_seed(1)
        x1 = torch.randn(100000, generator=gen, dtype=torch.float64)
        x, _ = euler_maruyama(partial(drift, score=score), g, x1, 1.0, 0.0, 1000, gen)
        print(f"{label}{name}: {report(x)}")
