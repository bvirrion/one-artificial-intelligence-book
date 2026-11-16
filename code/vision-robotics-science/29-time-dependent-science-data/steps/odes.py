"""Ch. 29's small differential equations and the models that learn them.

    oscillator(z) -> dz/dt for a damped oscillator, z = (x, v): x' = v, v' = -x - 0.1 v
    two_species(z) -> dz/dt for z = (a, b): a' = -0.5 a + 0.2 b^2, b' = 0.5 a - 0.2 b^2
    integrate(f, z0, times, h) -> states at `times` (increasing, from times[0]), by RK4 with
        steps of at most h between consecutive times; f maps (n, 2) states to (n, 2)
    observe(f, times, z0, noise, rng) -> noisy states at `times`
    Field(): an MLP from a state to its rate of change, 2 -> 32 -> 32 -> 2
    Flux(): an MLP from (a, b) to one flux g, 2 -> 32 -> 32 -> 1; the rate is (-g, +g),
        so a + b never changes
    fit(model, times, obs, h, steps=1500, extra=None) -> final loss; extra(model) is added
        to the loss
"""
import numpy as np
import torch


def oscillator(z):
    return torch.stack([z[..., 1], -z[..., 0] - 0.1 * z[..., 1]], -1)


def two_species(z):
    a, b = z[..., 0], z[..., 1]
    return torch.stack([-0.5 * a + 0.2 * b ** 2, 0.5 * a - 0.2 * b ** 2], -1)


def integrate(f, z0, times, h):
    z, out = z0, [z0]
    for dt in torch.diff(times):
        n = max(1, int(np.ceil(float(dt) / h)))
        step = dt / n
        for _ in range(n):
            k1 = f(z)
            k2 = f(z + step / 2 * k1)
            k3 = f(z + step / 2 * k2)
            k4 = f(z + step * k3)
            z = z + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(z)
    return torch.stack(out)


def observe(f, times, z0, noise, rng):
    with torch.no_grad():
        z = integrate(f, z0, times, 0.01)
    return z + noise * torch.tensor(rng.standard_normal(z.shape), dtype=torch.float32)


class Field(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(),
                                       torch.nn.Linear(32, 32), torch.nn.Tanh(),
                                       torch.nn.Linear(32, 2))

    def forward(self, z):
        return self.net(z)


class Flux(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(),
                                       torch.nn.Linear(32, 32), torch.nn.Tanh(),
                                       torch.nn.Linear(32, 1))

    def forward(self, z):
        g = self.net(z)
        return torch.cat([-g, g], -1)


def fit(model, times, obs, h, steps=1500, extra=None):
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(steps):
        loss = ((integrate(model, obs[0], times, h) - obs) ** 2).mean()
        if extra is not None:
            loss = loss + extra(model)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())
