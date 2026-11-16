"""Ch. 25's molecules, on lab.molgraphs's generated graphs: a SMILES-like string and its
parser, a canonical form, a hashed circular fingerprint, ring scaffolds and the splits they
give, a message-passing network, and a periodic lattice. Our own small versions, written for
teaching: the strings know three elements, single and double bonds and ring digits only.

    write(g, start=0, rank=None) -> str; parse(s) -> Graph (ValueError if invalid)
    canonical(g) -> the same string for every numbering of the same molecule
    fingerprint(g, radius=2, bits=1024) -> (bits,) 0/1 float32
    scaffold(g) -> canonical string of its rings and the chains between them ("" if none)
    random_split(n, seed) and scaffold_split(graphs) -> (train, test) index arrays
    Net(layers=4) and fit(graphs, y, steps) -> a trained net; predict(net, graphs)
"""
import zlib

import numpy as np
import torch
from lab import molgraphs
from torch import nn

BOND = {1: "", 2: "="}


def _neighbours(g):
    near = [[] for _ in range(g.n)]
    for a, b, o in g.bonds:
        near[a].append((int(b), int(o)))
        near[b].append((int(a), int(o)))
    return near


def write(g, start=0, rank=None):
    """A depth-first walk from `start`, neighbours in the order of `rank` (the numbering by
    default): each atom's letter, "=" before a double bond, a branch in parentheses, and a
    digit at both ends of each bond that closes a ring."""
    near, rank = _neighbours(g), np.arange(g.n) if rank is None else rank
    seen, closed = [False] * g.n, set()
    kids, rings = [[] for _ in range(g.n)], [[] for _ in range(g.n)]

    def walk(u, parent):
        seen[u] = True
        for v, o in sorted(near[u], key=lambda t: (rank[t[0]], t[0])):
            if v == parent or frozenset((u, v)) in closed:
                continue
            if seen[v]:                                     # a bond back to an earlier atom
                closed.add(frozenset((u, v)))
                digit = len(closed)
                rings[v].append((digit, o))
                rings[u].append((digit, o))
            else:
                kids[u].append((v, o))
                walk(v, u)

    walk(start, -1)

    def emit(u):
        s = str(g.atoms[u]) + "".join(BOND[o] + str(d) for d, o in sorted(rings[u]))
        for k, (v, o) in enumerate(kids[u]):
            part = BOND[o] + emit(v)
            s += part if k == len(kids[u]) - 1 else f"({part})"
        return s

    return emit(start)


def parse(s):
    """The graph a string describes; ValueError if it breaks the grammar or a valence."""
    atoms, bonds, stack, prev, order, rings = [], {}, [], None, 1, {}
    for ch in s:
        if ch in "CNO":
            atoms.append(ch)
            if prev is not None:
                bonds[(prev, len(atoms) - 1)] = order
            prev, order = len(atoms) - 1, 1
        elif ch == "=" and prev is not None:
            order = 2
        elif ch == "(" and prev is not None:
            stack.append(prev)
        elif ch == ")" and stack:
            prev = stack.pop()
        elif ch.isdigit() and prev is not None:
            if ch in rings:
                a, o = rings.pop(ch)
                if a == prev or (min(a, prev), max(a, prev)) in bonds:
                    raise ValueError("ring bond to itself or a bond twice")
                bonds[(min(a, prev), max(a, prev))] = max(o, order)
            else:
                rings[ch] = (prev, order)
            order = 1
        else:
            raise ValueError(f"grammar: unexpected {ch!r}")
    if not atoms or rings or stack or order != 1:
        raise ValueError("unfinished: an open ring or branch")
    used = np.zeros(len(atoms), int)
    for (a, b), o in bonds.items():
        used[a] += o
        used[b] += o
    if any(used[i] > molgraphs.VALENCE[e] for i, e in enumerate(atoms)):
        raise ValueError("valence exceeded")
    rows = sorted((a, b, o) for (a, b), o in bonds.items())
    return molgraphs.Graph(atoms, np.array(rows, int).reshape(-1, 3))


def free(atoms, bonds, i):
    """How many more bonds atom i can take: its valence minus the orders it already has."""
    return molgraphs.VALENCE[atoms[i]] - sum(o for a, b, o in bonds if i in (a, b))


def valid(s):
    try:
        parse(s)
    except ValueError:
        return False
    return True


def _ranks(g):
    """Atom classes refined from element, degree and hydrogens by their neighbours' classes
    and bond orders until stable: a Weisfeiler-Lehman colouring."""
    near = _neighbours(g)
    h, d = molgraphs.hydrogens(g), molgraphs.degree(g)
    colour = [(str(g.atoms[i]), int(d[i]), int(h[i])) for i in range(g.n)]
    for _ in range(g.n):
        new = [(colour[i], tuple(sorted((o, colour[v]) for v, o in near[i])))
               for i in range(g.n)]
        names = {c: k for k, c in enumerate(sorted(set(new)))}
        stable = len(names) == len(set(colour))
        colour = [names[c] for c in new]
        if stable:
            break
    names = {c: k for k, c in enumerate(sorted(set(colour)))}
    return np.array([names[c] for c in colour])


def canonical(g):
    """The smallest of the strings written from each start with neighbours ordered by their
    class: one string per molecule, whatever its numbering (checked by the tests)."""
    rank = _ranks(g)
    return min(write(g, s, rank) for s in range(g.n))


def fingerprint(g, radius=2, bits=1024):
    """A circular fingerprint in the manner of ECFP: each atom starts from a hash of its
    element, degree, hydrogens and ring membership; each round hashes it with its
    neighbours' identifiers and bond orders; every identifier met sets one bit."""
    near, ring = _neighbours(g), molgraphs.in_ring(g)
    h, d = molgraphs.hydrogens(g), molgraphs.degree(g)
    ident = [zlib.crc32(np.array([molgraphs.ELEMENTS.index(g.atoms[i]), d[i], h[i], ring[i]],
                                 np.int64).tobytes()) for i in range(g.n)]
    on = set(ident)
    for _ in range(radius):
        ident = [zlib.crc32(np.array([ident[i], *sorted(x for v, o in near[i]
                                                        for x in (o, ident[v]))],
                                     np.int64).tobytes()) for i in range(g.n)]
        on.update(ident)
    out = np.zeros(bits, np.float32)
    out[[k % bits for k in on]] = 1.0
    return out


def scaffold(g):
    """Bemis-Murcko style: strip atoms with one bond until none is left, keeping the ring
    systems and the chains that join them; its canonical string, or "" without a ring."""
    keep = np.ones(g.n, bool)
    while True:
        rows = [b for b in g.bonds if keep[b[0]] and keep[b[1]]]
        deg = np.bincount(np.array(rows, int)[:, :2].ravel(), minlength=g.n) if rows \
            else np.zeros(g.n, int)
        ends = keep & (deg <= 1)
        if not ends.any():
            break
        keep &= ~ends
    if not keep.any():
        return ""
    index = -np.ones(g.n, int)
    index[keep] = np.arange(keep.sum())
    rows = [(index[a], index[b], o) for a, b, o in g.bonds if keep[a] and keep[b]]
    return canonical(molgraphs.Graph(g.atoms[keep], np.array(sorted(rows), int)))


def random_split(n, seed=0, test=0.2):
    order = np.random.default_rng(seed).permutation(n)
    cut = int(round(n * (1 - test)))
    return np.sort(order[:cut]), np.sort(order[cut:])


def scaffold_split(graphs, test=0.2):
    """Whole scaffold groups to one side: the largest groups fill the training set, so the
    test set holds the rarer ring systems, as MoleculeNet's scaffold split does."""
    groups = {}
    for i, g in enumerate(graphs):
        groups.setdefault(scaffold(g), []).append(i)
    train, cut = [], int(round(len(graphs) * (1 - test)))
    ordered = sorted(groups.values(), key=lambda m: (-len(m), m[0]))
    for members in ordered:
        if len(train) + len(members) > cut:
            break
        train += members
    rest = sorted(set(range(len(graphs))) - set(train))
    return np.array(sorted(train)), np.array(rest)


class Net(nn.Module):
    """Message passing on the bonds, sums over neighbours, then the sum and the mean of the
    atoms' vectors through two layers to one number."""

    def __init__(self, layers=4, d=64):
        super().__init__()
        self.inp = nn.Linear(molgraphs.FEATURES, d)
        self.self_ = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.msg = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, x, edges, index, n_graphs):
        h = torch.relu(self.inp(x))
        for s, m in zip(self.self_, self.msg, strict=True):
            h = torch.relu(s(h) + m(molgraphs.scatter_sum(h[edges[0]], edges[1], len(h))))
        total = molgraphs.scatter_sum(h, index, n_graphs)
        count = molgraphs.scatter_sum(torch.ones(len(h), 1), index, n_graphs)
        return self.out(torch.cat([total, total / count], 1))[:, 0]


def fit(graphs, y, steps=3000, seed=0, layers=4):
    torch.manual_seed(seed)
    net, g = Net(layers), torch.Generator().manual_seed(seed)
    target = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        pick = torch.randint(0, len(graphs), (64,), generator=g).tolist()
        x, e, b = molgraphs.batch([graphs[i] for i in pick])
        loss = ((net(x, e, b, 64) - target[pick]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


def predict(net, graphs):
    out = []
    with torch.no_grad():
        for k in range(0, len(graphs), 512):
            part = graphs[k:k + 512]
            out.append(net(*molgraphs.batch(part), len(part)).numpy())
    return np.concatenate(out)
