"""Transcoders and attribution graphs on lab.gpt.GPT (Book 17 ch. 7).

A transcoder of block l replaces the block's feed-forward layer: it reads what the layer
reads, mlp_in.l (norm2's output), and is trained to write what the layer writes, mlp.l,
through m sparse features, k of them on at a time (TopK, as lab.sae):

    f = encode(x_in)    m codes, k of them nonzero
    y = decode(f)       f @ W_dec + b_dec, rescaled to the layer's output space

With a transcoder in every block, the model's feed-forward computation is a sum of
features, each written by a decoder row and read by later encoder rows. On one prompt, with
the attention patterns and the norms' scales frozen at their values on that prompt, and each
layer's error (the true output minus the transcoder's) added back as a constant, every logit
and every feature's pre-activation is an affine function of the earlier nodes: the token
embeddings, the features that are on, and the error nodes. attribution_graph computes that
function's coefficients by autograd through hooks on the real modules (the frozen attention
and norms are computed from the modules' own weights), so the graph is exact for the frozen
model:

    J[t, s]    d target t / d node s      (a feature node's value is its activation; an
                                           embedding or error node is a vector, value 1)
    A[t, s]    J[t, s] * value(s)          the direct effect of s on t
    bias[t]    t's value with every node at zero; sum_s A[t, s] + bias[t] = t

Targets are the pre-activations of the features that are on, and the answer logit. influence
follows Ameisen et al. (2025): the |A| rows normalised to sum to 1, and B = (I - W)^-1 - I,
the summed weight of all paths; a node's influence on the answer is its entry in the
answer's row. No global random state is used.
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from lab.corpus import batch
from lab.interp import collect


class Transcoder(nn.Module):
    def __init__(self, d: int, m: int, k: int):
        super().__init__()
        self.d, self.m, self.k = d, m, k
        self.W_enc = nn.Parameter(torch.zeros(d, m))
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.W_dec = nn.Parameter(torch.zeros(m, d))
        self.b_dec = nn.Parameter(torch.zeros(d))
        for name in ("in_mean", "out_mean"):
            self.register_buffer(name, torch.zeros(d))
        for name in ("in_scale", "out_scale"):
            self.register_buffer(name, torch.ones(()))

    def pre(self, x):
        """Pre-activations (..., m) of the layer's raw input x (..., d)."""
        return ((x - self.in_mean) / self.in_scale) @ self.W_enc + self.b_enc

    def encode(self, x):
        """Codes (..., m): the k largest pre-activations, ReLU'd; the rest 0."""
        pre = self.pre(x)
        top = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, top.indices, F.relu(top.values))

    def decode(self, f):
        """The layer's output (..., d) from codes f (..., m)."""
        return (f @ self.W_dec + self.b_dec) * self.out_scale + self.out_mean

    def forward(self, x):
        """(output, codes) for the layer's raw input x."""
        f = self.encode(x)
        return self.decode(f), f


def layer_data(model, block: int, data, windows: int = 1024, block_size=None, seed: int = 1):
    """(input, output) pairs (n, d) of one feed-forward layer over random windows of data."""
    x, _ = collect(model, data, f"mlp_in.{block}", windows, block_size, seed=seed)
    y, _ = collect(model, data, f"mlp.{block}", windows, block_size, seed=seed)
    return x, y


def train_transcoder(model, block: int, data, m: int, k: int, steps: int = 3000,
                     lr: float = 2e-3, batch_size: int = 2048, windows: int = 1024,
                     block_size=None, seed: int = 1) -> Transcoder:
    """Train a transcoder of one block's feed-forward layer on windows of data (a 1-D token
    tensor). Input and output are each normalised to mean squared norm 1 about their means;
    the loss is the squared error of the normalised output. The encoder starts as the
    decoder's transpose; the decoder rows are set to unit norm after every step (Adam).
    Returns it in eval mode with `.history`, (step, normalised error, L0) every 100 steps.
    """
    x, y = layer_data(model, block, data, windows, block_size, seed=seed)
    n, d = x.shape
    tc = Transcoder(d, m, k)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        tc.in_mean.copy_(x.mean(0))
        tc.out_mean.copy_(y.mean(0))
        tc.in_scale.copy_((x - tc.in_mean).pow(2).sum(1).mean().sqrt())
        tc.out_scale.copy_((y - tc.out_mean).pow(2).sum(1).mean().sqrt())
        tc.W_dec.copy_(F.normalize(torch.randn(m, d, generator=g), dim=1))
        tc.W_enc.copy_(tc.W_dec.T)
    xn = (x - tc.in_mean) / tc.in_scale
    yn = (y - tc.out_mean) / tc.out_scale
    opt = torch.optim.Adam(tc.parameters(), lr=lr)
    tc.history = []
    for step in range(steps):
        i = torch.randint(0, n, (batch_size,), generator=g)
        pre = xn[i] @ tc.W_enc + tc.b_enc
        top = pre.topk(k, dim=-1)
        f = torch.zeros_like(pre).scatter(-1, top.indices, F.relu(top.values))
        err = (f @ tc.W_dec + tc.b_dec - yn[i]).pow(2).sum(1).mean()
        opt.zero_grad()
        err.backward()
        opt.step()
        with torch.no_grad():
            tc.W_dec.copy_(F.normalize(tc.W_dec, dim=1))
        if step % 100 == 0 or step == steps - 1:
            tc.history.append((step, err.item(), (f > 0).float().sum(1).mean().item()))
    return tc.eval()


def _replace(model, transcoders: dict):
    """Hooks that swap each listed block's feed-forward output for its transcoder's."""
    return [model.blocks[b].feed_forward.register_forward_hook(
        lambda _m, args, _out, tc=tc: tc(args[0])[0]) for b, tc in transcoders.items()]


def replacement(model, transcoders: dict):
    """A callable ids -> logits: the model with every block in transcoders ({block:
    Transcoder}) computing its feed-forward output through the transcoder instead."""
    def run(ids):
        handles = _replace(model, transcoders)
        try:
            with torch.no_grad():
                return model(ids)
        finally:
            for h in handles:
                h.remove()
    return run


@torch.no_grad()
def transcoder_report(model, transcoders: dict, data, windows: int = 64,
                      seed: int = 2) -> dict:
    """How good a set of transcoders is, on `windows` windows of data drawn with `seed`:
    fvu {block: fraction of the layer's output variance unexplained}, l0 {block: mean codes
    on}, dead {block: share of features never on}; and the loss clean, with every listed layer
    replaced, with every listed layer mean-ablated (its output replaced by its mean over the
    same windows), and loss_recovered = (ablated - replaced) / (ablated - clean).
    """
    T = model.cfg.block_size
    ids, y = batch(data, T, windows, torch.Generator().manual_seed(seed))
    out = {"fvu": {}, "l0": {}, "dead": {}}
    for b, tc in transcoders.items():
        xb, yb = layer_data(model, b, data, windows, seed=seed)
        rec, f = tc(xb)
        out["fvu"][b] = ((yb - rec).pow(2).sum() / (yb - yb.mean(0)).pow(2).sum()).item()
        out["l0"][b] = (f > 0).float().sum(1).mean().item()
        out["dead"][b] = ((f > 0).sum(0) == 0).float().mean().item()
        out.setdefault("_mean", {})[b] = yb.mean(0)

    def loss(logits):
        return F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()

    clean = loss(model(ids))
    replaced = loss(replacement(model, transcoders)(ids))
    handles = [model.blocks[b].feed_forward.register_forward_hook(
        lambda _m, _a, o, mu=out["_mean"][b]: mu.expand_as(o)) for b in transcoders]
    try:
        ablated = loss(model(ids))
    finally:
        for h in handles:
            h.remove()
    del out["_mean"]
    out.update(loss_clean=clean, loss_replaced=replaced, loss_ablated=ablated,
               loss_recovered=(ablated - replaced) / (ablated - clean))
    return out


@dataclass
class Graph:
    """An attribution graph of one prediction. nodes[i] is (kind, block, position, index):
    ("embed", -1, p, token), ("feature", l, p, j), ("error", l, p, -1) or ("logit", N, T-1,
    token). values[i] is a feature's activation, else 1. J, A (n, n) as the module docstring
    says, rows the targets; bias (n,), each target's constant; target is the answer logit's
    index; tokens the prompt's ids."""
    nodes: list
    values: torch.Tensor
    J: torch.Tensor
    A: torch.Tensor
    bias: torch.Tensor
    target: int
    tokens: list
    meta: dict = field(default_factory=dict)

    def index(self, node) -> int:
        return self.nodes.index(tuple(node))


def _frozen_hooks(model, record):
    """Hooks that freeze, at the values in record, every norm's scale and every attention
    pattern; each module's output is recomputed from its own weights and its input."""
    handles = []

    def norm_hook(name, norm):
        def fn(_m, args, _out):
            x = args[0]
            c = x - x.mean(-1, keepdim=True)
            return c / record["std"][name] * norm.weight + norm.bias
        return norm.register_forward_hook(fn)

    for b, block in enumerate(model.blocks):
        handles.append(norm_hook(f"norm1.{b}", block.norm1))
        handles.append(norm_hook(f"norm2.{b}", block.norm2))
        att = block.attention

        def att_hook(_m, args, _out, att=att, b=b):
            x = args[0]
            B, T, d = x.shape
            mixed = record["pattern"][b] @ att.split(att.value(x))
            return att.out(mixed.transpose(1, 2).reshape(B, T, d))

        handles.append(att.register_forward_hook(att_hook))
    handles.append(norm_hook("final", model.norm))
    return handles


def _record(model, transcoders, ids):
    """One clean pass: the norms' scales, the attention patterns, each layer's input, the
    transcoders' codes and errors."""
    rec = {"std": {}, "pattern": {}, "codes": {}, "error": {}, "mlp_in": {}}
    handles = []

    def std_hook(name, norm):
        def fn(_m, args):
            x = args[0]
            rec["std"][name] = (x.var(-1, unbiased=False, keepdim=True) + norm.eps).sqrt()
        return norm.register_forward_pre_hook(fn)

    for b, block in enumerate(model.blocks):
        handles += [std_hook(f"norm1.{b}", block.norm1), std_hook(f"norm2.{b}", block.norm2)]
        att = block.attention

        def pat(_m, args, att=att, b=b):
            x = args[0]
            T = x.shape[1]
            q, k = att.split(att.query(x)), att.split(att.key(x))
            s = (q @ k.transpose(-2, -1) / att.head_d**0.5).masked_fill(
                att.future[:T, :T], float("-inf"))
            rec["pattern"][b] = s.softmax(-1)

        handles.append(att.register_forward_pre_hook(pat))
        tc = transcoders[b]

        def ff(_m, args, out, tc=tc, b=b):
            rec["mlp_in"][b] = args[0]
            y, f = tc(args[0])
            rec["codes"][b], rec["error"][b] = f, out - y

        handles.append(block.feed_forward.register_forward_hook(ff))
    handles.append(std_hook("final", model.norm))
    try:
        with torch.no_grad():
            logits = model(ids)
    finally:
        for h in handles:
            h.remove()
    return rec, logits


def attribution_graph(model, transcoders: dict, ids, token: int) -> Graph:
    """The attribution graph of `token` as the next token after ids (1, T), with a transcoder
    for every block. Exact for the model with attention and norm scales frozen at this input
    and the transcoders' errors added back."""
    if sorted(transcoders) != list(range(len(model.blocks))):
        raise ValueError("attribution_graph needs a transcoder for every block")
    T, n_blocks = ids.shape[1], len(model.blocks)
    rec, _ = _record(model, transcoders, ids)
    where = torch.arange(T)
    embed = (model.token(ids) + model.position(where)).detach().requires_grad_(True)
    blocks = range(n_blocks)
    codes = {b: rec["codes"][b].detach().clone().requires_grad_(True) for b in blocks}
    errors = {b: rec["error"][b].detach().clone().requires_grad_(True) for b in blocks}
    pres = {}
    handles = _frozen_hooks(model, rec)
    handles.append(model.blocks[0].register_forward_pre_hook(lambda _m, _a: (embed,)))
    for b in range(n_blocks):
        tc = transcoders[b]

        def ff(_m, args, _out, tc=tc, b=b):
            pres[b] = tc.pre(args[0])
            return tc.decode(codes[b]) + errors[b]

        handles.append(model.blocks[b].feed_forward.register_forward_hook(ff))
    try:
        logit = model(ids)[0, -1, token]
    finally:
        for h in handles:
            h.remove()

    nodes, values = [], []
    groups = []  # (node indices, function of the gradients -> J of those nodes)
    nodes += [("embed", -1, p, int(ids[0, p])) for p in range(T)]
    values += [1.0] * T
    groups.append((list(range(T)), lambda g: (g[0][0] * embed[0]).sum(-1)))
    targets = []
    for b in range(n_blocks):
        on = (codes[b][0] > 0).nonzero()
        first = len(nodes)
        for p, j in on.tolist():
            nodes.append(("feature", b, p, j))
            values.append(codes[b][0, p, j].item())
            targets.append((len(nodes) - 1, pres[b][0, p, j]))
        groups.append((list(range(first, len(nodes))),
                       lambda g, b=b, on=on: g[1 + b][0][on[:, 0], on[:, 1]]))
        first = len(nodes)
        nodes += [("error", b, p, -1) for p in range(T)]
        values += [1.0] * T
        groups.append((list(range(first, len(nodes))),
                       lambda g, b=b: (g[1 + n_blocks + b][0] * errors[b][0]).sum(-1)))
    nodes.append(("logit", n_blocks, T - 1, token))
    values.append(1.0)
    targets.append((len(nodes) - 1, logit))
    n = len(nodes)
    vals = torch.tensor(values)
    J, bias = torch.zeros(n, n), torch.zeros(n)
    inputs = [embed] + [codes[b] for b in blocks] + [errors[b] for b in blocks]
    for i, (row, t) in enumerate(targets):
        grads = torch.autograd.grad(t, inputs, retain_graph=i < len(targets) - 1,
                                    materialize_grads=True)
        with torch.no_grad():
            for ix, fn in groups:
                if ix:
                    J[row, ix] = fn(grads)
        bias[row] = t.item() - (J[row] * vals).sum().item()
    A = J * vals
    return Graph(nodes, vals, J, A, bias, n - 1, ids[0].tolist())


def influence(graph: Graph) -> torch.Tensor:
    """Each node's influence on the answer: the |A| rows normalised to sum to 1 (W), and the
    answer's row of (I - W)^-1 - I, the summed weight of every path from the node."""
    W = graph.A.abs()
    W = W / W.sum(1, keepdim=True).clamp(min=1e-12)
    n = W.shape[0]
    B = torch.linalg.inv(torch.eye(n, dtype=torch.float64) - W.double()) - torch.eye(n)
    return B[graph.target].float()


def error_share(graph: Graph) -> float:
    """The share of the answer's influence that starts at error nodes rather than embeddings:
    every path starts at one of the two."""
    inf = influence(graph)
    err = sum(inf[i] for i, nd in enumerate(graph.nodes) if nd[0] == "error")
    emb = sum(inf[i] for i, nd in enumerate(graph.nodes) if nd[0] == "embed")
    return float(err / (err + emb))


def prune(graph: Graph, keep: float = 0.8) -> Graph:
    """The graph restricted to the fewest features carrying `keep` of the features' total
    influence on the answer, with every embedding, error node and the answer kept. The kept
    features' share is in .meta["kept"], their number in .meta["features"]."""
    inf = influence(graph)
    feats = [i for i, nd in enumerate(graph.nodes) if nd[0] == "feature"]
    order = sorted(feats, key=lambda i: -inf[i].item())
    total = sum(inf[i].item() for i in feats)
    chosen, acc = [], 0.0
    for i in order:
        if total == 0 or acc >= keep * total:
            break
        chosen.append(i)
        acc += inf[i].item()
    kept = sorted(set(chosen) | {i for i, nd in enumerate(graph.nodes) if nd[0] != "feature"})
    ix = torch.tensor(kept)
    meta = {"kept": acc / total if total else 0.0, "features": len(chosen)}
    return Graph([graph.nodes[i] for i in kept], graph.values[ix], graph.J[ix][:, ix],
                 graph.A[ix][:, ix], graph.bias[ix], kept.index(graph.target), graph.tokens,
                 meta)


def predicted_effect(graph: Graph, changes: dict) -> float:
    """The change of the answer logit that the frozen graph predicts when features are set to
    new values, changes {(block, position, index): value}: each change travels along J in
    block order, through every feature that stays on, at slope 1."""
    delta = torch.zeros(len(graph.nodes))
    for (b, p, j), v in changes.items():
        i = graph.index(("feature", b, p, j))
        delta[i] = v - graph.values[i]
    fixed = {graph.index(("feature", b, p, j)) for b, p, j in changes}
    for i, nd in enumerate(graph.nodes):
        if nd[0] in ("feature", "logit") and i not in fixed:
            delta[i] = delta[i] + graph.J[i] @ delta
    return delta[graph.target].item()


def intervene(model, transcoders: dict, ids, changes: dict):
    """Logits of the real model (attention and norms recomputed, every feed-forward layer its
    own) with features set to new values, changes {(block, position, index): value}: the
    difference times the feature's decoder row is added to that layer's output there."""
    handles = []
    for b in sorted({c[0] for c in changes}):
        tc = transcoders[b]
        mine = {(p, j): v for (bb, p, j), v in changes.items() if bb == b}

        def ff(_m, args, out, tc=tc, mine=mine):
            f = tc.encode(args[0])
            out = out.clone()
            for (p, j), v in mine.items():
                out[:, p] += (v - f[:, p, j])[:, None] * tc.W_dec[j] * tc.out_scale
            return out

        handles.append(model.blocks[b].feed_forward.register_forward_hook(ff))
    try:
        with torch.no_grad():
            return model(ids)
    finally:
        for h in handles:
            h.remove()
