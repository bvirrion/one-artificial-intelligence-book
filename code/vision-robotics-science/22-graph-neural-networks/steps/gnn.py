"""Ch. 22's networks on graphs, in plain torch: message passing with lab.molgraphs's
scatter_sum, the graph convolution of Kipf and Welling, and readouts of a whole graph.

    aggregate(h, edge_index, n, how="sum") -> for each node, the sum, mean or max of the
        rows of h at its neighbours
    MessagePassing(d_in, d_out, how="sum"): h_i <- relu(W_self h_i + W_msg agg_j h_j)
    gcn_weights(edge_index, n) -> the edge weights of D^-1/2 (A + I) D^-1/2, self-loops
        included, as (edge_index, weight)
    GCNLayer(d_in, d_out): h <- relu(D^-1/2 (A + I) D^-1/2 h W)
    readout(h, batch_index, n_graphs, how="sum") -> one row per graph
    Net(kind, d_in, d_hidden, d_out, layers, how="sum", residual=False, pool="sum")
    fit(model, graphs, targets, steps) and predict(model, graphs): graph regression
    communities(n, k, ...) -> x, edge_index, labels, known, rest: a graph of communities
    train_nodes(model, x, edges, label, known, rest, steps) -> accuracy on the rest
    sampler(edge_index, n) and subgraph(sample, targets, fanouts, rng): neighbour sampling
    trees(n, depth, seed): the tree task of over-squashing
"""
import numpy as np
import torch
from lab.molgraphs import scatter_sum
from torch import nn


def aggregate(h, edge_index, n, how="sum"):
    src, dst = edge_index
    if how == "sum":
        return scatter_sum(h[src], dst, n)
    if how == "mean":
        count = scatter_sum(torch.ones(len(dst), 1), dst, n).clamp(min=1)
        return scatter_sum(h[src], dst, n) / count
    out = torch.full((n, h.shape[1]), -torch.inf)
    out = out.scatter_reduce(0, dst[:, None].expand(-1, h.shape[1]), h[src], "amax")
    return torch.where(torch.isinf(out), torch.zeros_like(out), out)    # no neighbours: 0


class MessagePassing(nn.Module):
    def __init__(self, d_in, d_out, how="sum"):
        super().__init__()
        self.self_, self.msg, self.how = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out), how

    def forward(self, h, edge_index):
        m = aggregate(h, edge_index, len(h), self.how)
        return torch.relu(self.self_(h) + self.msg(m))


def gcn_weights(edge_index, n):
    loops = torch.arange(n).repeat(2, 1)
    e = torch.cat([edge_index, loops], 1)
    deg = scatter_sum(torch.ones(e.shape[1]), e[1], n)
    return e, deg[e[0]].rsqrt() * deg[e[1]].rsqrt()


class GCNLayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)

    def forward(self, h, edge_index, weights=None):
        e, w = weights if weights is not None else gcn_weights(edge_index, len(h))
        hw = self.lin(h)
        return torch.relu(scatter_sum(w[:, None] * hw[e[0]], e[1], len(h)))


def readout(h, batch_index, n_graphs, how="sum"):
    if how == "sum":
        return scatter_sum(h, batch_index, n_graphs)
    return aggregate(h, torch.stack([torch.arange(len(h)), batch_index]), n_graphs, how)


class Net(nn.Module):
    """An input layer, `layers` layers of message passing ("mp") or graph convolution
    ("gcn"), each optionally with a residual connection, and a linear head on each node or,
    with pool set, on each graph's readout."""

    def __init__(self, kind, d_in, d_hidden, d_out, layers, how="sum", residual=False,
                 pool="sum"):
        super().__init__()
        self.inp = nn.Linear(d_in, d_hidden)
        make = (lambda: MessagePassing(d_hidden, d_hidden, how)) if kind == "mp" else \
            (lambda: GCNLayer(d_hidden, d_hidden))
        self.layers = nn.ModuleList(make() for _ in range(layers))
        self.head, self.residual, self.pool = nn.Linear(d_hidden, d_out), residual, pool

    def embed(self, x, edge_index):
        h = torch.relu(self.inp(x))
        for layer in self.layers:
            h = h + layer(h, edge_index) if self.residual else layer(h, edge_index)
        return h

    def forward(self, x, edge_index, batch_index=None, n_graphs=None):
        h = self.embed(x, edge_index)
        if batch_index is None:
            return self.head(h)
        return self.head(readout(h, batch_index, n_graphs, self.pool))


def fit(model, graphs, targets, steps=2000, batch_size=64, lr=3e-3, seed=0):
    """Train a graph-level regressor by mean squared error on batches of whole graphs."""
    from lab.molgraphs import batch
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    y = torch.tensor(targets, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        pick = torch.randint(0, len(graphs), (batch_size,), generator=g).tolist()
        x, e, b = batch([graphs[i] for i in pick])
        loss = ((model(x, e, b, batch_size)[:, 0] - y[pick]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def predict_all(model, graphs):
    from lab.molgraphs import batch
    with torch.no_grad():
        x, e, b = batch(graphs)
        return model(x, e, b, len(graphs)).numpy()


def predict(model, graphs):
    return predict_all(model, graphs)[:, 0]


def communities(n=600, k=3, degree_in=6.0, degree_out=0.8, signal=0.5, seed=0, labelled=20):
    """A graph of k equal communities: each node has about degree_in neighbours inside its
    community and degree_out outside, drawn edge by edge so that large graphs stay sparse;
    its features are its community's one-hot times `signal` plus unit noise. Returns x,
    edge_index (both directions), the labels, `labelled` labelled nodes per community and
    the rest."""
    rng = np.random.default_rng(seed)
    label = np.repeat(np.arange(k), n // k)
    size = n // k
    m_in, m_out = int(n * degree_in / 2), int(n * degree_out / 2)
    a = rng.integers(0, n, m_in)
    b = label[a] * size + rng.integers(0, size, m_in)              # same community
    c = rng.integers(0, n, m_out)
    d = (label[c] + rng.integers(1, k, m_out)) % k * size + rng.integers(0, size, m_out)
    i, j = np.concatenate([a, c]), np.concatenate([b, d])
    keep = i != j
    edges = torch.tensor(np.stack([np.r_[i[keep], j[keep]], np.r_[j[keep], i[keep]]]))
    x = torch.tensor(np.eye(k)[label] * signal + rng.normal(0, 1, (n, k))).float()
    known = np.concatenate([np.flatnonzero(label == c)[:labelled] for c in range(k)])
    return x, edges, torch.tensor(label), known, np.setdiff1d(np.arange(n), known)


def train_nodes(model, x, edges, label, known, rest, steps=200, lr=0.01):
    """Full-batch training on the labelled nodes; accuracy on the others."""
    torch.manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    for _ in range(steps):
        loss = nn.functional.cross_entropy(model(x, edges)[known], label[known])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float((model(x, edges).argmax(1) == label)[rest].float().mean())


def sampler(edge_index, n):
    """Neighbour sampling: sample(nodes, fanout, rng) -> (sources, targets), `fanout`
    neighbours of each node drawn with replacement (none for a node without any)."""
    src, dst = edge_index.numpy()
    order = np.argsort(dst, kind="stable")
    src, ptr = src[order], np.searchsorted(dst[order], np.arange(n + 1))

    def sample(nodes, fanout, rng):
        deg = ptr[nodes + 1] - ptr[nodes]
        nodes, deg = nodes[deg > 0], deg[deg > 0]
        step = (rng.random((len(nodes), fanout)) * deg[:, None]).astype(int)
        pick = ptr[nodes][:, None] + step
        return src[pick].ravel(), np.repeat(nodes, fanout)

    return sample


def subgraph(sample, targets, fanouts, rng):
    """The nodes and sampled edges that `len(fanouts)` layers need to compute the targets,
    renumbered: (nodes, local edge_index, the targets' local indices)."""
    frontier, sources, ends = targets, [], []
    for fanout in fanouts:
        s, t = sample(frontier, fanout, rng)
        sources.append(s)
        ends.append(t)
        frontier = np.unique(np.concatenate([frontier, s]))
    nodes = np.unique(np.concatenate([targets, *sources]))
    local = lambda v: np.searchsorted(nodes, v)                     # noqa: E731
    e = np.stack([local(np.concatenate(sources)), local(np.concatenate(ends))])
    return nodes, torch.from_numpy(e), local(targets)


def trees(n, depth, seed):
    """n binary trees of the given depth, batched: each leaf holds a one-hot key and a one-hot
    label, the root the key of one leaf. Returns x, edge_index, the asked labels and the
    roots' indices."""
    rng, size, leaves = np.random.default_rng(seed), 2 ** (depth + 1) - 1, 2 ** depth
    x = np.zeros((n, size, 2 * leaves), np.float32)
    keys = np.argsort(rng.random((n, leaves)), 1)
    labels = rng.integers(0, leaves, (n, leaves))
    rows, first = np.arange(n), size - leaves
    for leaf in range(leaves):
        x[rows, first + leaf, keys[:, leaf]] = 1
        x[rows, first + leaf, leaves + labels[:, leaf]] = 1
    ask = rng.integers(0, leaves, n)
    x[rows, 0, keys[rows, ask]] = 1                                  # the root's key
    off = rows[:, None] * size
    child = (off + np.arange(1, size)[None]).ravel()
    parent = (off + (np.arange(1, size)[None] - 1) // 2).ravel()
    e = torch.tensor(np.stack([np.r_[child, parent], np.r_[parent, child]]))
    x = torch.from_numpy(x.reshape(-1, 2 * leaves))
    return x, e, torch.tensor(labels[rows, ask]), off[:, 0]
