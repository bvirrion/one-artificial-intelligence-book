import torch
from lab.toy2d import modes_covered
from s03_langevin import RING, langevin, spread

if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    start = torch.randn(4000, 2, generator=g)
    for step in (0.005, 0.01, 0.015):
        x = langevin(RING.score, start, step, 1000, g)
        cover = modes_covered(x, RING)
        theory = 0.1 / (1 - step / (2 * 0.1 ** 2)) ** 0.5
        print(f"step {step:.3f}: modes {cover['modes']}, near a cluster {cover['quality']:.3f},"
              f" spread {spread(x):.4f} (one Gaussian, in theory: {theory:.4f})")
