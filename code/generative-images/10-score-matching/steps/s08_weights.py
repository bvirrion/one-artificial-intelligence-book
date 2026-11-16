import torch
from lab.toy2d import mixture
from s07_one_level import langevin

TWO = mixture("two_modes")  # weights 0.8 at (-1.5, 0) and 0.2 at (1.5, 0), spread 0.3

if __name__ == "__main__":
    g = torch.Generator().manual_seed(4)
    exact = TWO.sample(4000, g)
    print(f"exact samples: share on the left mode {(exact[:, 0] < 0).float().mean():.3f}")
    start = 6 * torch.rand(4000, 2, generator=g) - 3
    x, done = start, 0
    for n_steps in (100, 1000, 10000, 100000):
        x = langevin(TWO.score, x, 0.01, n_steps - done, g)
        done = n_steps
        print(f"Langevin, exact score, {n_steps:6d} steps: share on the left mode"
              f" {(x[:, 0] < 0).float().mean():.3f}")
