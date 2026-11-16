"""Exercise 1: the high-quality share of true samples at several audit radii, against the
chi distribution with two degrees of freedom, 1 - exp(-r^2 / 2)."""
import math

import _path  # noqa: F401
import torch
from s01_acceptance import GRID, audit

x = GRID.sample(20000, torch.Generator().manual_seed(1))
for radius in (1.0, 2.0, 2.146, 3.0, 4.0):
    modes, quality = audit(x, radius)
    print(f"radius {radius:5.3f} sd: modes {modes}, quality {quality:.4f},"
          f" formula {1 - math.exp(-radius ** 2 / 2):.4f}")
