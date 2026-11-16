import torch
from s01_energy import grid, log_partition
from s03_langevin import RING
from s06_cd import contrastive, train

if __name__ == "__main__":
    test = RING.sample(4000, torch.Generator().manual_seed(1))
    pts, _ = grid(6.0, 241)
    near = torch.cdist(pts, RING.means.float()).min(1).values < 0.3
    for alpha in (0.01, 0.0):
        for steps in (500, 1000, 2000):
            energy = train(contrastive, steps=steps, alpha=alpha)
            with torch.no_grad():
                e = energy(pts)
                ll = (-energy(test) - log_partition(energy, 6.0, 241)).mean()
                mass = torch.softmax(-e, 0)[near].sum()
            print(f"alpha {alpha:4.2f}, {steps:4d} steps: energy on data {energy(test).mean():7.2f},"
                  f" lowest {e.min():7.2f}; mass near the clusters {mass:.3f};"
                  f" test log-likelihood {ll:.3f}")
