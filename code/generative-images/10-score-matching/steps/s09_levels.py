import math

import torch
from s01_true_score import RING
from s02_explicit import errors, score_net, train
from s05_dsm import dsm

SIGMAS = torch.logspace(math.log10(3.0), math.log10(0.05), 10)  # geometric, 3 down to 0.05


class NoiseConditional(torch.nn.Module):
    """s(x, sigma): the score of the data blurred by noise of size sigma, for every sigma."""

    def __init__(self, seed=0):
        super().__init__()
        self.net = score_net(seed, extra=1)

    def forward(self, x, sigma):
        log_sigma = torch.log(torch.as_tensor(sigma)).expand(len(x), 1)
        return self.net(torch.cat([x, log_sigma], 1)) / torch.as_tensor(sigma).view(-1, 1)


def train_ncsn(mix, sigmas=SIGMAS, steps=4000, n=1024, seed=0):
    """One noise level per example, drawn uniformly from the list; the loss of s05 at each."""
    model, g = NoiseConditional(seed), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(steps):
        x = mix.sample(n, g)
        sigma = sigmas[torch.randint(len(sigmas), (n,), generator=g)][:, None]
        z = torch.randn(x.shape, generator=g)
        loss = ((sigma * model(x + sigma * z, sigma) + z) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


if __name__ == "__main__":
    model, alone = train_ncsn(RING), train(dsm(0.05), steps=4000, n=1024)
    for sigma in (3.0, 0.5, 0.05):
        level = SIGMAS[(SIGMAS - sigma).abs().argmin()].item()
        e = errors(lambda x, s=level: model(x, s), RING.convolved(level).score)
        print(f"noise-conditional at sigma {level:.2f}: error by distance"
              f" {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}")
    e = errors(alone, RING.convolved(0.05).score)
    print(f"one level only, sigma 0.05:          error by distance"
          f" {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}")
