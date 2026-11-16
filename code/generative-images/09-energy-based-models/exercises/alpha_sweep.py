"""Exercise 7: the weight alpha on the squared energies, CD-10, 2,000 steps."""
import _path  # noqa: F401
import torch
from s01_energy import grid, log_partition
from s03_langevin import RING
from s06_cd import contrastive, train

test = RING.sample(4000, torch.Generator().manual_seed(1))
pts, _ = grid(6.0, 241)
for alpha in (1.0, 0.1, 0.01, 0.001, 0.0):
    energy = train(contrastive, alpha=alpha)
    with torch.no_grad():
        e = energy(pts)
        ll = (-energy(test) - log_partition(energy, 6.0, 241)).mean()
    print(f"alpha {alpha:5.3f}: energy on data {energy(test).mean():7.2f}, lowest {e.min():7.2f},"
          f" highest {e.max():7.2f}; test log-likelihood {ll:.3f}")
