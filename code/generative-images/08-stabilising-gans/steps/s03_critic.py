import math

import torch
from lab.toy2d import mixture
from s01_lines import mlp
from scipy.optimize import linear_sum_assignment

RING = mixture("ring8")
TURN = torch.tensor([[math.cos(math.pi / 8), -math.sin(math.pi / 8)],
                     [math.sin(math.pi / 8), math.cos(math.pi / 8)]])


def data(n, g):
    return RING.sample(n, g)


def turned(n, g):
    """The ring turned by 22.5 degrees: same mean, same spread, every cluster moved."""
    return RING.sample(n, g) @ TURN.T


def w1_exact(n=1000, seed=5):
    """W1 between two samples of n points: the best one-to-one matching."""
    g = torch.Generator().manual_seed(seed)
    cost = torch.cdist(data(n, g), turned(n, g)).numpy()
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].mean())


def gradient_norms(f, x, y, g):
    """|grad f| at points on straight lines between real and generated samples."""
    a = torch.rand(len(x), 1, generator=g)
    mid = (a * x + (1 - a) * y).requires_grad_(True)
    return torch.autograd.grad(f(mid).sum(), mid)[0].norm(dim=1)


def train_critic(constrain=None, penalty=None, steps=2000, n=256, seed=0, layers=None):
    """Maximise E_p f - E_q f, with a constraint after each step or a penalty in the loss."""
    f, g = layers or mlp(seed=seed), torch.Generator().manual_seed(seed)
    opt = torch.optim.RMSprop(f.parameters(), lr=1e-3)
    for _ in range(steps):
        x, y = data(n, g), turned(n, g)
        loss = f(y).mean() - f(x).mean() + (penalty(f, x, y, g) if penalty else 0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if constrain:
            constrain(f)
    return f


def report(f, seed=1):
    g = torch.Generator().manual_seed(seed)
    x, y = data(4096, g), turned(4096, g)
    norms = gradient_norms(f, x, y, g)
    with torch.no_grad():
        gap = (f(x).mean() - f(y).mean()).item()
    top = norms.max().item()
    return gap, norms.mean().item(), top, gap / top if top > 0 else float("nan")


def clip(c):
    def constrain(f):
        with torch.no_grad():
            for p in f.parameters():
                p.clamp_(-c, c)
    return constrain


if __name__ == "__main__":
    print(f"W1 between the ring and the turned ring (1,000-point matching): {w1_exact():.3f}")
    gap, mean, top, bound = report(train_critic(clip(0.01)))
    print(f"clipped critic, c = 0.01: E_p f - E_q f {gap:.4f}; |grad f| mean {mean:.4f},"
          f" max {top:.4f}; gap / max {bound:.3f}")
