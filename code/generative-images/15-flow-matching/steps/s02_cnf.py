import math
import time

import torch
from lab.denoisers import MLPDenoiser
from lab.toy2d import mixture

RING = mixture("ring8")


def log_likelihood(v, x0, steps=10):
    """log p(x0) of the flow dx/dt = v(x, t), by Euler from the data at t = 0 to the noise at
    t = 1, plus the integral of the exact divergence of v along the path (two backward passes
    in two dimensions)."""
    x, total = x0, torch.zeros(len(x0))
    for i in range(steps):
        t = torch.full((len(x),), i / steps)
        x = x if x.requires_grad else x.requires_grad_()
        vx = v(x, t)
        div = sum(torch.autograd.grad(vx[:, j].sum(), x, create_graph=True)[0][:, j]
                  for j in range(2))
        x, total = x + vx / steps, total + div / steps
    return -0.5 * (x ** 2).sum(1) - math.log(2 * math.pi) + total


def timed(loss_fn, n=50):
    model, g = MLPDenoiser(2, width=128, depth=3), torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    start = time.perf_counter()
    for _ in range(n):
        value = loss_fn(model, RING.sample(256, g), g)
        opt.zero_grad()
        value.backward()
        opt.step()
    return (time.perf_counter() - start) / n, float(value.detach())


def fm(model, x0, g):  # the loss of this chapter, written out in the next section
    t, noise = torch.rand(len(x0), generator=g), torch.randn(x0.shape, generator=g)
    return ((model((1 - t[:, None]) * x0 + t[:, None] * noise, t) - (noise - x0)) ** 2).mean()


if __name__ == "__main__":
    cnf, cnf_loss = timed(lambda m, x, g: -log_likelihood(m, x).mean())
    fmt, _ = timed(fm)
    print(f"maximum likelihood, 10 Euler steps: {1000 * cnf:6.1f} ms per training step,"
          f" loss {cnf_loss:.3f} after 50")
    print(f"flow matching:                    {1000 * fmt:6.1f} ms per training step;"
          f" ratio {cnf / fmt:.0f}")
