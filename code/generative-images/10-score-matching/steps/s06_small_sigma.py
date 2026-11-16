import torch
from s01_true_score import RING
from s02_explicit import errors, train
from s05_dsm import dsm

if __name__ == "__main__":
    g = torch.Generator().manual_seed(2)
    x = RING.sample(4096, g)
    for sigma in (0.3, 0.1, 0.03, 0.01):
        z = torch.randn(x.shape, generator=g)
        target, signal = -z / sigma, RING.convolved(sigma).score(x + sigma * z)
        noise = (target - signal).pow(2).sum(1).mean().sqrt()
        e = errors(train(dsm(sigma)), RING.convolved(sigma).score)
        print(f"sigma {sigma:4.2f}: |target| {target.norm(dim=1).mean():7.1f},"
              f" rms target minus true score {noise:7.1f}; error by distance"
              f" {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}")
