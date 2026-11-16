import torch
from s01_points import RING, points


def sample_kde(train, h, n, generator):
    """Pick a training point at random, then add Gaussian noise of spread h."""
    idx = torch.randint(0, len(train), (n,), generator=generator)
    return train[idx] + h * torch.randn(n, train.shape[1], generator=generator)


if __name__ == "__main__":
    train, test = points()
    print(
        f"test points:     mean true log-density {RING.log_density(test).mean().item():7.3f}"
    )
    for h in (0.003, 0.05, 0.5):
        s = sample_kde(train, h, 2000, torch.Generator().manual_seed(2))
        print(
            f"bandwidth {h:5}: mean true log-density {RING.log_density(s).mean().item():7.3f}"
        )
