import torch
from s01_true_score import RING, nearest
from torch import nn

BINS = ((0.0, 0.3), (0.3, 1.0), (1.0, 9.0))


def score_net(seed=0, width=128, extra=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2 + extra, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, 2))


def train(loss, steps=2000, n=256, seed=0):
    net, g = score_net(seed), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        value = loss(net, RING.sample(n, g), g)
        opt.zero_grad()
        value.backward()
        opt.step()
    return net


def errors(score, truth=RING.score, seed=1):
    """Median relative error |s - truth| / |truth| on uniform points in [-3, 3]^2, by distance
    to the nearest cluster centre."""
    x = 6 * torch.rand(20000, 2, generator=torch.Generator().manual_seed(seed)) - 3
    d, true = nearest(x), truth(x)
    with torch.no_grad():
        err = (score(x) - true).norm(dim=1) / true.norm(dim=1)
    return [err[(d >= a) & (d < b)].median().item() for a, b in BINS]


def explicit(net, x, g):
    """Regress on the true score at data points: possible only because we know it."""
    return ((net(x) - RING.score(x)) ** 2).sum(1).mean()


if __name__ == "__main__":
    e = errors(train(explicit))
    print("median relative error by distance to the nearest centre:"
          f" < 0.3: {e[0]:.3f}; 0.3 to 1: {e[1]:.3f}; > 1: {e[2]:.3f}")
