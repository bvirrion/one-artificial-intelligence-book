import math

import torch
from lab.diffusion import ddim_grid
from s01_baseline import S, quality, trained


def ddim_step(model, x, k, k_next, g, eta=0.0):
    """Guess x0 from the noise guess at step k, then put it back at step k_next's noise level:
    the guessed noise, plus fresh noise in proportion eta."""
    ab, ab_next = float(S.alpha_bar[k]), float(S.alpha_bar[k_next])
    eps = model(x, torch.full((len(x),), k / S.T))
    x0 = (x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)
    sigma = eta * math.sqrt((1 - ab_next) / (1 - ab) * (1 - ab / ab_next))
    x = math.sqrt(ab_next) * x0 + math.sqrt(1 - ab_next - sigma ** 2) * eps
    return x + sigma * torch.randn(x.shape, generator=g) if sigma > 0 else x


def ddim(model, x, ks, g, eta=0.0):
    """DDIM along the decreasing steps ks, ending at k = 0."""
    with torch.no_grad():
        for k, k_next in zip(ks, ks[1:] + [0], strict=True):
            x = ddim_step(model, x, k, k_next, g, eta)
    return x


if __name__ == "__main__":
    model = trained()
    for steps in (1000, 50, 10):
        g = torch.Generator().manual_seed(1)
        x = ddim(model, torch.randn(4000, 2, generator=g), ddim_grid(S.T, steps), g)
        print(f"DDIM, {steps:4d} calls: {quality(x)}")
