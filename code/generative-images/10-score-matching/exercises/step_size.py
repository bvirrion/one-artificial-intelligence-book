"""Exercise 5: annealed Langevin with steps of eps * sigma^2 for eps = 0.005, 0.02 and 0.08."""
import _path  # noqa: F401
import torch
from lab.toy2d import modes_covered
from s01_true_score import RING
from s08_weights import TWO
from s09_levels import SIGMAS, train_ncsn
from s10_annealed import annealed

two, ring = train_ncsn(TWO), train_ncsn(RING)
for eps in (0.005, 0.02, 0.08):
    g = torch.Generator().manual_seed(5)
    start = 6 * torch.rand(4000, 2, generator=g) - 3
    left = (annealed(two, start, g, eps=eps)[:, 0] < 0).float().mean()
    cover = modes_covered(annealed(ring, start, g, eps=eps), RING.convolved(SIGMAS[-1].item()))
    print(f"eps {eps:.3f}: two modes, left share {left:.3f}; ring: modes {cover['modes']},"
          f" near a cluster {cover['quality']:.3f}")
