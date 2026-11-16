import torch
from lab.toy2d import modes_covered
from s01_true_score import RING
from s02_explicit import train
from s05_dsm import dsm


def langevin(score, x, step, n_steps, g):
    for _ in range(n_steps):
        x = x + step * score(x) + (2 * step) ** 0.5 * torch.randn(x.shape, generator=g)
    return x


if __name__ == "__main__":
    net, noisy = train(dsm(0.1)), RING.convolved(0.1)
    g = torch.Generator().manual_seed(3)
    start = 6 * torch.rand(4000, 2, generator=g) - 3
    for name, score in (("exact score", noisy.score), ("learned score", net)):
        with torch.no_grad():
            x = langevin(score, start, 0.002, 1000, g)
        cover = modes_covered(x, noisy)
        print(f"{name:13s}: modes {cover['modes']}, near a cluster {cover['quality']:.3f},"
              f" counts {cover['counts']}")
