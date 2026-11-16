"""Weekend problem: how many noise levels? L geometric levels from 3 to 0.05 (L = 1: 0.05 only),
1,000 Langevin steps in all, on two_modes (left share, truth 0.8) and on the ring (coverage and
the largest and smallest cluster counts)."""
import math

import _path  # noqa: F401
import torch
from lab.toy2d import modes_covered
from s01_true_score import RING
from s08_weights import TWO
from s09_levels import train_ncsn
from s10_annealed import annealed

for L in (1, 2, 3, 5, 10, 20):
    sigmas = torch.logspace(math.log10(3.0), math.log10(0.05), L) if L > 1 else torch.tensor([0.05])
    steps = 1000 // L
    g = torch.Generator().manual_seed(5)
    start = 6 * torch.rand(4000, 2, generator=g) - 3
    x = annealed(train_ncsn(TWO, sigmas), start, g, sigmas, steps=steps)
    y = annealed(train_ncsn(RING, sigmas), start, g, sigmas, steps=steps)
    c = modes_covered(y, RING.convolved(0.05))
    print(f"L {L:2d} ({steps:4d} steps each): two modes, left share {(x[:, 0] < 0).float().mean():.3f};"
          f" ring: modes {c['modes']}, near {c['quality']:.3f}, counts {min(c['counts'])} to"
          f" {max(c['counts'])}")
