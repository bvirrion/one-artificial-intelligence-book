"""Exercise 6: the largest noise level. Ten geometric levels from sigma_max down to 0.05 on
two_modes, whose modes are 3 apart; the left mode's share after annealed Langevin."""
import math

import _path  # noqa: F401
import torch
from s08_weights import TWO
from s09_levels import train_ncsn
from s10_annealed import annealed

for top in (0.3, 1.0, 3.0, 10.0):
    sigmas = torch.logspace(math.log10(top), math.log10(0.05), 10)
    model, g = train_ncsn(TWO, sigmas), torch.Generator().manual_seed(5)
    x = annealed(model, 6 * torch.rand(4000, 2, generator=g) - 3, g, sigmas)
    print(f"sigma_max {top:4.1f}: left share {(x[:, 0] < 0).float().mean():.3f} (truth 0.800)")
