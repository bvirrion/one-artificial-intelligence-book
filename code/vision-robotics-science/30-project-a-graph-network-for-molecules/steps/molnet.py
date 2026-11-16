"""The project's graph network: chapter 22's message passing, with one message per bond and
the bond's order (and, with `geo`, its length) as edge features; chapter 25's readout.

    batch(mols, geo=False) -> x, edges, edge_features, graph_index
    Net(layers=4, how="sum", pool="both", geo=False)
    fit(mols, y, valid, ...) -> the net at its best validation error (early stopping)
    predict(net, mols) -> gaps in eV
"""
import numpy as np
import qm9
import torch
from lab.molgraphs import scatter_sum
from torch import nn

D, CUTOFF, RBF = 64, 3.0, 16


def atom_features(m):
    deg = np.bincount(m.bonds[:, :2].ravel(), minlength=m.n)
    x = np.zeros((m.n, 13), np.float32)
    x[np.arange(m.n), [qm9.ELEMENTS.index(e) for e in m.atoms]] = 1
    x[np.arange(m.n), 4 + np.clip(deg, 1, 4) - 1] = 1
    x[np.arange(m.n), 8 + np.clip(m.h, 0, 3)] = 1
    x[:, 12] = qm9.in_ring(m)
    return x


def edge_list(m, geo):
    """Both directions of every bond, with its order; with geo, also every other pair of
    heavy atoms closer than CUTOFF (order 0), and each edge's length."""
    order = {}
    for a, b, o in m.bonds:
        order[(a, b)] = order[(b, a)] = o
    if geo:
        dist = np.linalg.norm(m.pos[:, None] - m.pos[None], axis=2)
        pairs = [(a, b) for a in range(m.n) for b in range(m.n)
                 if a != b and ((a, b) in order or dist[a, b] < CUTOFF)]
    else:
        pairs = sorted(order)
    rows = np.array(pairs, int).reshape(-1, 2)
    kind = np.array([order.get(p, 0) for p in pairs], int)
    length = np.linalg.norm(m.pos[rows[:, 0]] - m.pos[rows[:, 1]], axis=1)
    return rows, kind, length


def edge_features(kind, length, geo):
    f = np.zeros((len(kind), 4 + (RBF if geo else 0)), np.float32)
    f[np.arange(len(kind)), kind] = 1
    if geo:
        centres = np.linspace(0.9, CUTOFF, RBF)
        f[:, 4:] = np.exp(-((length[:, None] - centres) / 0.15) ** 2)
    return f


_MADE = {}


def _parts(m, geo):
    """Each molecule's arrays, made once: training asks for them thousands of times."""
    key = (id(m), geo)
    if key not in _MADE:
        rows, kind, length = edge_list(m, geo)
        _MADE[key] = atom_features(m), rows, edge_features(kind, length, geo)
    return _MADE[key]


def batch(mols, geo=False):
    xs, es, fs, idx, start = [], [], [], [], 0
    for k, m in enumerate(mols):
        x, rows, f = _parts(m, geo)
        xs.append(x)
        es.append(rows + start)
        fs.append(f)
        idx.append(np.full(m.n, k))
        start += m.n
    cat = np.concatenate
    return (torch.from_numpy(cat(xs)), torch.from_numpy(cat(es).T.copy()),
            torch.from_numpy(cat(fs)), torch.from_numpy(cat(idx)))


def aggregate(msg, dst, n, how):
    if how == "sum":
        return scatter_sum(msg, dst, n)
    if how == "mean":
        count = scatter_sum(torch.ones(len(dst), 1), dst, n).clamp(min=1)
        return scatter_sum(msg, dst, n) / count
    out = torch.full((n, msg.shape[1]), -torch.inf)
    out = out.scatter_reduce(0, dst[:, None].expand(-1, msg.shape[1]), msg, "amax")
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)


class Net(nn.Module):
    """h_i <- h_i + relu(W_self h_i + agg_j W_msg [h_j, e_ji]), `layers` times; then the
    sum, the mean or both of the atoms' vectors through two layers to one number."""

    def __init__(self, layers=4, how="sum", pool="both", geo=False):
        super().__init__()
        e = 4 + (RBF if geo else 0)
        self.how, self.pool = how, pool
        self.inp = nn.Linear(13, D)
        self.self_ = nn.ModuleList(nn.Linear(D, D) for _ in range(layers))
        self.msg = nn.ModuleList(nn.Linear(D + e, D) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(D * (2 if pool == "both" else 1), D), nn.ReLU(),
                                 nn.Linear(D, 1))

    def forward(self, x, edges, ef, index, n_graphs):
        h = torch.relu(self.inp(x))
        src, dst = edges
        for s, m in zip(self.self_, self.msg, strict=True):
            msg = m(torch.cat([h[src], ef], 1))
            h = h + torch.relu(s(h) + aggregate(msg, dst, len(h), self.how))
        total = scatter_sum(h, index, n_graphs)
        mean = total / scatter_sum(torch.ones(len(h), 1), index, n_graphs)
        pooled = {"sum": total, "mean": mean, "both": torch.cat([total, mean], 1)}[self.pool]
        return self.out(pooled)[:, 0]


def predict(net, mols, geo=False):
    out = []
    with torch.no_grad():
        for k in range(0, len(mols), 500):
            part = mols[k:k + 500]
            out.append(net(*batch(part, geo), len(part)).numpy())
    return np.concatenate(out) * net.scale + net.shift


def fit(mols, valid, steps=6000, seed=0, check=500, **kw):
    """Adam on the mean absolute error of the standardised gap, a cosine schedule, batches of
    64; every `check` steps the validation error is measured and the best weights kept."""
    torch.manual_seed(seed)
    net, g = Net(**kw), torch.Generator().manual_seed(seed)
    geo = kw.get("geo", False)
    y = np.array([m.gap for m in mols])
    net.shift, net.scale = float(y.mean()), float(y.std())
    target = torch.tensor((y - net.shift) / net.scale, dtype=torch.float32)
    yv = np.array([m.gap for m in valid])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, state, curve = np.inf, None, []
    for step in range(1, steps + 1):
        pick = torch.randint(0, len(mols), (64,), generator=g).tolist()
        loss = (net(*batch([mols[i] for i in pick], geo), 64) - target[pick]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % check == 0:
            err = float(np.abs(predict(net.eval(), valid, geo) - yv).mean())
            net.train()
            curve.append(err)
            if err < best:
                best, state = err, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    net.curve = curve
    return net.eval()
