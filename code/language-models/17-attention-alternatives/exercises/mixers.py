"""Chapter 17's sequence mixers: small versions written here, not the papers' code.

Each maps (B, T, d) to (B, T, d) and can replace a block's attention. Each also has
start(batch) and step(x, state) for one token at a time; forward and step agree.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def causal_conv(u, kernel):
    """y[:, t] = sum over j <= t of kernel[:, j] u[:, t - j]; u (B, T, d), kernel (d, T)."""
    T = u.shape[1]
    padded = F.pad(u.transpose(1, 2), (T - 1, 0))  # T - 1 zeros on the left only
    weight = kernel[:, :T].flip(-1).unsqueeze(1)  # (d, 1, T)
    return F.conv1d(padded, weight, groups=u.shape[2]).transpose(1, 2)


class SSM(nn.Module):
    """A diagonal linear state space, the same at every step: per channel,
    h_t = a h_{t-1} + b u_t and y_t = c . h_t + skip u_t, with n decays a in (0, 1)."""

    def __init__(self, d, n=8):
        super().__init__()
        self.inp, self.gate, self.out = (nn.Linear(d, d, bias=False) for _ in range(3))
        rates = torch.logspace(-2, 0, n).repeat(d, 1)  # decays from 0.99 to 0.37
        self.log_rate = nn.Parameter(rates.log())
        self.b = nn.Parameter(torch.randn(d, n) / math.sqrt(n))
        self.c = nn.Parameter(torch.randn(d, n) / math.sqrt(n))
        self.skip = nn.Parameter(torch.ones(d))

    def decays(self):
        return torch.exp(-self.log_rate.exp())

    def kernel(self, T):
        """K[:, j] = sum over states of c a^j b: the response to an input j steps back."""
        powers = self.decays()[..., None] ** torch.arange(T)  # (d, n, T)
        return torch.einsum("dn,dnt,dn->dt", self.b, powers, self.c)

    def forward(self, x):
        u = self.inp(x)
        y = causal_conv(u, self.kernel(x.shape[1])) + self.skip * u
        return self.out(y * F.silu(self.gate(x)))

    def start(self, batch):
        return torch.zeros(batch, *self.b.shape)

    def step(self, x, h):
        u = self.inp(x)
        h = self.decays() * h + self.b * u[..., None]
        y = (h * self.c).sum(-1) + self.skip * u
        return self.out(y * F.silu(self.gate(x))), h


class Selective(nn.Module):
    """A selective state space after Mamba: step size, b and c come from each token."""

    def __init__(self, d, n=8):
        super().__init__()
        self.inp, self.gate, self.out = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.step_size = nn.Linear(d, d)
        self.to_b, self.to_c = nn.Linear(d, n, bias=False), nn.Linear(d, n, bias=False)
        A = torch.arange(1, n + 1).float().repeat(d, 1)  # rates 1, 2, .., n per channel
        self.log_A = nn.Parameter(A.log())
        self.skip = nn.Parameter(torch.ones(d))

    def inputs(self, x):
        """Per token: decays a, what is added to the state, c, and u."""
        u = self.inp(x)
        step = F.softplus(self.step_size(u))[..., None]  # (.., d, 1), positive
        a = torch.exp(-step * self.log_A.exp())  # (.., d, n), between 0 and 1
        added = step * self.to_b(u)[..., None, :] * u[..., None]  # (.., d, n)
        return a, added, self.to_c(u), u

    def forward(self, x):
        a, added, c, u = self.inputs(x)
        h, ys = self.start(x.shape[0]), []
        for t in range(x.shape[1]):
            h = a[:, t] * h + added[:, t]
            ys.append((h * c[:, t, None, :]).sum(-1))
        y = torch.stack(ys, 1) + self.skip * u
        return self.out(y * F.silu(self.gate(x)))

    def start(self, batch):
        return torch.zeros(batch, *self.log_A.shape)

    def step(self, x, h):
        """One token: x (B, d) and state h (B, d, n) -> output (B, d), new state."""
        a, added, c, u = self.inputs(x)
        h = a * h + added
        y = (h * c[:, None, :]).sum(-1) + self.skip * u
        return self.out(y * F.silu(self.gate(x))), h


class RWKV(nn.Module):
    """RWKV-style time mixing: an average of values weighted by exp(key), decaying by
    exp(-w) a step, with a bonus u for the current token, read through a receptance."""

    def __init__(self, d):
        super().__init__()
        self.key, self.value, self.receptance, self.out = (
            nn.Linear(d, d, bias=False) for _ in range(4))
        self.mix = nn.Parameter(torch.full((3, d), 0.5))  # token shift for k, v, r
        self.log_w = nn.Parameter(torch.linspace(-3, 1, d))  # decay w = exp(log_w)
        self.bonus = nn.Parameter(torch.zeros(d))

    def project(self, x, previous):
        layers = (self.key, self.value, self.receptance)
        pairs = zip(layers, self.mix, strict=True)
        return [f(previous + m * (x - previous)) for f, m in pairs]

    def start(self, batch):
        zero = torch.zeros(batch, self.bonus.shape[0])
        return zero, zero, zero, torch.full_like(zero, -1e30)  # x_{t-1}, num, den, p

    def recur(self, k, v, state):
        """One step of the weighted average, kept as num / den, scaled by exp(-p)."""
        num, den, p = state
        top = torch.maximum(p, self.bonus + k)
        now, then = torch.exp(self.bonus + k - top), torch.exp(p - top)
        wkv = (then * num + now * v) / (then * den + now)
        top = torch.maximum(p - self.log_w.exp(), k)
        now, then = torch.exp(k - top), torch.exp(p - self.log_w.exp() - top)
        return wkv, (then * num + now * v, then * den + now, top)

    def forward(self, x):
        previous = F.pad(x, (0, 0, 1, -1))  # x_{t-1}, zeros before the first token
        k, v, r = self.project(x, previous)
        state, outs = self.start(x.shape[0])[1:], []
        for t in range(x.shape[1]):
            wkv, state = self.recur(k[:, t], v[:, t], state)
            outs.append(wkv)
        return self.out(torch.sigmoid(r) * torch.stack(outs, 1))

    def step(self, x, state):
        previous, *rest = state
        k, v, r = self.project(x, previous)
        wkv, rest = self.recur(k, v, tuple(rest))
        return self.out(torch.sigmoid(r) * wkv), (x, *rest)
