import torch
from lab.images import load_digits
from torch import nn


def digit_energy(seed=0, width=128):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Flatten(), nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, 1), nn.Flatten(0))


def descend(E, x, k=20, step=1.0, noise=0.005, g=None):
    """Du and Mordatch's sampler: k gradient steps on the energy with a little noise, kept in
    the pixel range."""
    for _ in range(k):
        x = x.detach().requires_grad_(True)
        grad = torch.autograd.grad(E(x).sum(), x)[0]
        x = (x - step * grad + noise * torch.randn(x.shape, generator=g)).clamp(0, 1)
    return x.detach()


def train_digits(steps=2000, n=128, alpha=1.0, seed=0):
    """Chains from a replay buffer (5 % fresh noise), energies kept near 0 by alpha."""
    x_train, g = load_digits()[0], torch.Generator().manual_seed(seed)
    E, buffer = digit_energy(seed), torch.rand(5000, 1, 8, 8, generator=g)
    opt = torch.optim.Adam(E.parameters(), lr=1e-4)
    for _ in range(steps):
        real = x_train[torch.randint(len(x_train), (n,), generator=g)]
        idx = torch.randint(len(buffer), (n,), generator=g)
        fresh = (torch.rand(n, 1, 1, 1, generator=g) < 0.05).float()
        begin = fresh * torch.rand(n, 1, 8, 8, generator=g) + (1 - fresh) * buffer[idx]
        fake = descend(E, begin, g=g)
        buffer[idx] = fake
        e_real, e_fake = E(real), E(fake)
        loss = e_real.mean() - e_fake.mean() + alpha * (e_real ** 2 + e_fake ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return E, buffer


if __name__ == "__main__":
    E, buffer = train_digits()
    x_train, _, x_test, _ = load_digits()
    g = torch.Generator().manual_seed(1)
    short = descend(E, torch.rand(500, 1, 8, 8, generator=g), g=g)
    with torch.no_grad():
        for name, x in (("test digits", x_test), ("buffer", buffer), ("20 steps from noise", short),
                        ("uniform noise", torch.rand(500, 1, 8, 8, generator=g))):
            near = torch.cdist(x.flatten(1), x_train.flatten(1)).min(1).values.median()
            print(f"{name:20s}: energy {E(x).mean():6.3f}, median distance to a training digit"
                  f" {near:.3f}")
