import math

import torch
from s01_1d import MEAN, STD, d_loss, mlp, real


def normal_pdf(x, mean, std):
    return torch.exp(-0.5 * ((x - mean) / std) ** 2) / (std * math.sqrt(2 * math.pi))


def frozen_fake(n, g):
    """A generator that does not learn: samples of q = N(-1, 1)."""
    return -1.0 + torch.randn(n, 1, generator=g)


def train_discriminator(fake, steps=3000, n=512, seed=0):
    """Logistic regression of real against fake, to convergence, with the generator frozen."""
    D, g = mlp(seed=1), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(D.parameters(), lr=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        d_loss(D, real(n, g), fake(n, g)).backward()
        opt.step()
    return D


def optimum(x):
    """D*(x) = p(x) / (p(x) + q(x))."""
    p, q = normal_pdf(x, MEAN, STD), normal_pdf(x, -1.0, 1.0)
    return p / (p + q)


if __name__ == "__main__":
    D = train_discriminator(frozen_fake)
    x = torch.linspace(-3, 3, 601).unsqueeze(1)
    with torch.no_grad():
        learned, best = torch.sigmoid(D(x)), optimum(x)
    gap = (learned - best).abs().max()
    print(f"largest gap between D and p / (p + q) on [-3, 3]: {gap:.3f}")
    for point in (-1.0, 0.0, 0.5, 1.0, 1.5):
        i = int(round((point + 3) * 100))
        print(f"x = {point:4.1f}: D {learned[i, 0]:.3f}, p / (p + q) {best[i, 0]:.3f}")
