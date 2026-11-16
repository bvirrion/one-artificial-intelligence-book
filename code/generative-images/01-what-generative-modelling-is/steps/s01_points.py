import torch
from lab.toy2d import mixture

RING = mixture("ring8")  # eight Gaussians of spread 0.1 on a circle of radius 2


def points(n=2000):
    """Training and test points: two independent draws from the same distribution."""
    train = RING.sample(n, torch.Generator().manual_seed(0))
    test = RING.sample(n, torch.Generator().manual_seed(1))
    return train, test


if __name__ == "__main__":
    train, test = points()
    print("train", tuple(train.shape), " test", tuple(test.shape))
    print("train mean", [round(v, 3) for v in train.mean(0).tolist()])
    print("first three training points:")
    for p in train[:3].tolist():
        print(f"   ({p[0]:6.3f}, {p[1]:6.3f})")
    ceiling = RING.log_density(test).mean().item()
    print(f"the true density's mean log-likelihood on the test points: {ceiling:.3f}")
