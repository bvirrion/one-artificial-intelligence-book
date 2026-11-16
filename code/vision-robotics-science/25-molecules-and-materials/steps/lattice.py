"""Ch. 25's material: a square lattice of two kinds of atom, A and B, generated. The unit
cell is SIDE x SIDE sites and repeats in both directions, so the site at the right edge has
the site at the left edge as its neighbour. Each site's energy is its kind's on-site term
plus half of a pair term with each of its four neighbours, invented for teaching.

    cell(seed) -> (SIDE * SIDE,) kinds 0 or 1; energies(kinds) -> per-site energies
    edges(wrap) -> (2, E) neighbour pairs, both directions, with or without the bonds that
        cross the cell's boundary; border() -> (sites,) 0 inside, 1 on an edge, 2 a corner
    SiteNet(): message passing on the sites; fit(cells, wrap) -> SiteNet
"""
import numpy as np
import torch
from lab.molgraphs import scatter_sum
from torch import nn

SIDE = 6
ONSITE = np.array([0.0, 0.3])
PAIR = np.array([[-1.0, -0.4], [-0.4, -0.7]])


def _neighbours(wrap):
    pairs = []
    for r in range(SIDE):
        for c in range(SIDE):
            for dr, dc in ((0, 1), (1, 0)):
                r2, c2 = r + dr, c + dc
                if wrap or (r2 < SIDE and c2 < SIDE):
                    pairs.append((r * SIDE + c, (r2 % SIDE) * SIDE + c2 % SIDE))
    return np.array(pairs)


def edges(wrap):
    p = _neighbours(wrap)
    return torch.tensor(np.concatenate([p, p[:, ::-1]]).T.copy())


def cell(seed):
    rng = np.random.default_rng([seed, 25])
    return (rng.random(SIDE * SIDE) < rng.uniform(0.2, 0.8)).astype(int)


def energies(kinds):
    """The true energies always count all four neighbours: the material is periodic."""
    out = ONSITE[kinds].copy()
    for a, b in _neighbours(True):
        out[a] += PAIR[kinds[a], kinds[b]] / 2
        out[b] += PAIR[kinds[a], kinds[b]] / 2
    return out


def border():
    r, c = np.divmod(np.arange(SIDE * SIDE), SIDE)
    return np.isin(r, (0, SIDE - 1)).astype(int) + np.isin(c, (0, SIDE - 1)).astype(int)


class SiteNet(nn.Module):
    def __init__(self, d=32, layers=2):
        super().__init__()
        self.inp = nn.Linear(2, d)
        self.self_ = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.msg = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.out = nn.Linear(d, 1)

    def forward(self, kinds, edge_index):
        h = torch.relu(self.inp(nn.functional.one_hot(kinds, 2).float()))
        for s, m in zip(self.self_, self.msg, strict=True):
            h = torch.relu(s(h) + m(scatter_sum(h[edge_index[0]], edge_index[1], len(h))))
        return self.out(h)[:, 0]


def _stack(cells, wrap):
    """Many cells as one graph of disjoint copies."""
    e, n = edges(wrap), SIDE * SIDE
    big = torch.cat([e + k * n for k in range(len(cells))], 1)
    return torch.tensor(np.concatenate(cells)), big


def fit(cells, wrap, steps=1500, seed=0):
    torch.manual_seed(seed)
    net = SiteNet()
    kinds, e = _stack(cells, wrap)
    target = torch.tensor(np.concatenate([energies(c) for c in cells]), dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = ((net(kinds, e) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def predict(net, cells, wrap):
    with torch.no_grad():
        kinds, e = _stack(cells, wrap)
        return net(kinds, e).numpy().reshape(len(cells), -1)
