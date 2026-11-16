import torch
from lab.toy2d import mixture, modes_covered

RING = mixture("ring8")  # eight Gaussians of spread 0.1 on a circle of radius 2


def langevin(score, x, step, n_steps, g):
    """Unadjusted Langevin: x <- x + step * score(x) + sqrt(2 step) * noise."""
    for _ in range(n_steps):
        x = x + step * score(x) + (2 * step) ** 0.5 * torch.randn(x.shape, generator=g)
    return x


def spread(x):
    """Root mean square distance from each sample to its nearest cluster centre, per axis."""
    d2 = torch.cdist(x.double(), RING.means).min(1).values ** 2
    return (d2.mean() / 2).sqrt().item()


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    start = torch.randn(4000, 2, generator=g)
    print(f"exact samples: spread {spread(RING.sample(4000, g)):.4f} (the truth is 0.1)")
    for step in (1e-4, 1e-3):
        x = langevin(RING.score, start, step, 1000, g)
        cover = modes_covered(x, RING)
        print(f"step {step:.0e}, 1,000 steps: modes {cover['modes']}, near a cluster"
              f" {cover['quality']:.3f}, spread {spread(x):.4f}, counts {cover['counts']}")
