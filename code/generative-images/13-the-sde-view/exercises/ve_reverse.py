"""Exercise 5: the reverse SDE and the probability flow ODE for the VE SDE of s05, with the
exact score, on the line, in 1000 steps; the start is N(0, sigma_max^2 + data variance)."""
import math
from functools import partial

import _path  # noqa: F401
import torch
from s02_sde import euler_maruyama
from s04_fokker_planck import MIX
from s05_vp_ve import S0, S1, ve_diffusion
from s06_reverse import report


def score(x, t):
    return MIX.convolved(math.sqrt((S0 * (S1 / S0) ** t) ** 2 - S0 ** 2 + 1e-12)).score(
        x[:, None])[:, 0]


def drift(x, t, half):
    return -(0.5 if half else 1.0) * ve_diffusion(t) ** 2 * score(x, t)


for n in (1000, 100):
    for name, half, g in (("SDE", False, ve_diffusion), ("ODE", True, lambda t: 0.0)):
        gen = torch.Generator().manual_seed(1)
        x1 = torch.randn(100000, generator=gen, dtype=torch.float64)
        x1 = x1 * math.sqrt(S1 ** 2 + 1.39)
        x, _ = euler_maruyama(partial(drift, half=half), g, x1, 1.0, 0.0, n, gen)
        print(f"VE {name}, {n:4d} steps: {report(x)}")
