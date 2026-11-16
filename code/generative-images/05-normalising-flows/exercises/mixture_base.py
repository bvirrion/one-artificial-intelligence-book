"""Exercise 8: the same flow with a base distribution of eight Gaussians on a ring."""
import math

import _path  # noqa: F401
import torch
from lab.toy2d import mixture, modes_covered
from s06_stack import Flow, fit


class MixtureBaseFlow(Flow):
    """The base is an equal mixture of eight N(c_k, 0.3^2 I) on a circle of radius 2."""

    def __init__(self, **kw):
        super().__init__(**kw)
        a = torch.arange(8) * math.pi / 4
        self.register_buffer("centres", 2 * torch.stack([a.cos(), a.sin()], 1))

    def log_prob(self, x):
        z, logdet = self.to_base(x)
        d2 = ((z[:, None] - self.centres) ** 2).sum(-1) / 0.3**2
        log_base = torch.logsumexp(-0.5 * d2, 1) - math.log(8 * 2 * math.pi * 0.3**2)
        return log_base + logdet

    def sample(self, n, generator):
        k = torch.randint(8, (n,), generator=generator)
        x = self.centres[k] + 0.3 * torch.randn(n, 2, generator=generator)
        for layer in reversed(self.layers):
            x = layer.inverse(x)
        return x


mix = mixture("ring8")
train = mix.sample(4000, torch.Generator().manual_seed(0))
test = mix.sample(4000, torch.Generator().manual_seed(1))
for name, flow in (("Gaussian base", Flow()), ("mixture base", MixtureBaseFlow())):
    fit(flow, train)
    with torch.no_grad():
        quality = modes_covered(flow.sample(20000, torch.Generator().manual_seed(2)), mix)["quality"]
        print(f"{name:14s} test log-likelihood {flow.log_prob(test).mean():.3f},"
              f" samples within 3 sd of a mode {quality:.3f}")
