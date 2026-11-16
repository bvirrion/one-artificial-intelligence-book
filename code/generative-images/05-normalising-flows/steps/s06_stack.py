import math

import torch
from lab.toy2d import mixture
from s04_coupling import AffineCoupling
from torch import nn


class Flow(nn.Module):
    """Couplings with alternating masks over a standard Gaussian base distribution."""

    def __init__(self, dim=2, layers=8, hidden=64, bound=2.0, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        masks = [torch.arange(dim) % 2 == i % 2 for i in range(layers)]
        self.layers = nn.ModuleList(AffineCoupling(m, hidden, bound) for m in masks)

    def to_base(self, x):
        logdet = torch.zeros(len(x))
        for layer in self.layers:
            x, ld = layer(x)
            logdet = logdet + ld
        return x, logdet

    def log_prob(self, x):
        """Exact: log N(f(x); 0, I) + log |det df/dx|."""
        z, logdet = self.to_base(x)
        return -0.5 * (z**2).sum(1) - 0.5 * z.shape[1] * math.log(2 * math.pi) + logdet

    def sample(self, n, generator):
        x = torch.randn(n, self.layers[0].mask.numel(), generator=generator)
        for layer in reversed(self.layers):
            x = layer.inverse(x)
        return x


def fit(flow, x, steps=2000, lr=1e-3, seed=0, loss_fn=None):
    """Maximum likelihood: minimise the mean negative log-likelihood of minibatches."""
    loss_fn = loss_fn or (lambda f, xb: -f.log_prob(xb).mean())
    g, opt = torch.Generator().manual_seed(seed), torch.optim.Adam(flow.parameters(), lr=lr)
    for _ in range(steps):
        loss = loss_fn(flow, x[torch.randint(len(x), (256,), generator=g)])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return flow


if __name__ == "__main__":
    mix = mixture("moons")
    train = mix.sample(4000, torch.Generator().manual_seed(0))
    test = mix.sample(4000, torch.Generator().manual_seed(1))
    flow = fit(Flow(), train)
    with torch.no_grad():
        print(f"test log-likelihood per point: flow {flow.log_prob(test).mean():.4f},"
              f" true density {mix.log_density(test).mean():.4f}")
        print(f"one point, exactly: flow {flow.log_prob(test[:1]).item():.6f}")
