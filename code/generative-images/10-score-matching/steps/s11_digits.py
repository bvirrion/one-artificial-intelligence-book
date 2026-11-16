import math

import torch
from lab.images import load_digits
from s07_one_level import langevin
from torch import nn

SIGMAS = torch.logspace(math.log10(4.0), math.log10(0.04), 10)


class DigitScore(nn.Module):
    """s(x, sigma) on 64 pixels: a perceptron on pixels and log sigma, divided by sigma."""

    def __init__(self, width=256, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(65, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, 64))

    def forward(self, x, sigma):
        s = torch.as_tensor(sigma).expand(len(x), 1)
        return self.net(torch.cat([x, s.log()], 1)) / s


def train_digits(steps=6000, n=256, seed=0):
    x_train, g = load_digits()[0].flatten(1), torch.Generator().manual_seed(seed)
    model = DigitScore(seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x = x_train[torch.randint(len(x_train), (n,), generator=g)]
        sigma = SIGMAS[torch.randint(len(SIGMAS), (n,), generator=g)][:, None]
        z = torch.randn(x.shape, generator=g)
        loss = ((sigma * model(x + sigma * z, sigma) + z) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def sample(model, n, g, keep=(), steps=100, eps=0.02):
    """Annealed Langevin from uniform noise; also the chains after the levels in keep."""
    x, kept = torch.rand(n, 64, generator=g), []
    with torch.no_grad():
        for i, sigma in enumerate(SIGMAS.tolist()):
            x = langevin(lambda y, s=sigma: model(y, s), x, eps * sigma ** 2, steps, g)
            if i in keep:
                kept.append(x.clone())
    return x, kept


if __name__ == "__main__":
    model, g = train_digits(), torch.Generator().manual_seed(6)
    x_train, _, x_test, _ = load_digits()
    x, _ = sample(model, 500, g)
    with torch.no_grad():  # one last step to the expected clean image, x + sigma^2 s
        clean = x + SIGMAS[-1] ** 2 * model(x, SIGMAS[-1].item())
    for name, s in (("test digits", x_test.flatten(1)), ("annealed samples", x),
                    ("denoised, clamped to 0..1", clean.clamp(0, 1))):
        near = torch.cdist(s, x_train.flatten(1)).min(1).values
        print(f"{name:26s}: median distance to a training digit {near.median():.3f},"
              f" pixel range {s.min():.2f} to {s.max():.2f}")
