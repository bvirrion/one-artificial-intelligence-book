"""Reading and editing the activations of lab.gpt.GPT (Book 17 ch. 1 and 3), through forward
hooks only.

Nothing here copies GPT's forward: every value is caught or replaced on its way through the
real modules, so what the tools report is what the model computes. Sites are named activations
of a model with N blocks and h heads:

    embed          the token and position sum, the input of block 0           (B, T, d)
    attn_in.l      norm1's output, what block l's attention reads             (B, T, d)
    pattern.l      attention weights of block l (read only)                   (B, h, T, T)
    head.l.j       head j's mixed values in block l, before the out map       (B, T, d_h)
    attn.l         block l's attention output, before the residual add        (B, T, d)
    mlp_in.l       norm2's output, what block l's feed-forward layer reads    (B, T, d)
    neurons.l      the feed-forward layer's hidden units after GELU           (B, T, 4d)
    mlp.l          block l's feed-forward output, before the residual add     (B, T, d)
    resid.l        the residual stream after block l                          (B, T, d)
    final          the final norm's output, what the head reads               (B, T, d)

The residual stream after block l is embed + sum over k <= l of (attn.k + mlp.k), exactly
(tested). A head's share of attn.l is head.l.j @ W_O[:, j d_h:(j+1) d_h]^T, and the h shares
sum to attn.l, since out has no bias (head_output).

A patch is a function of the site's tensor that returns its replacement, or a pair (positions,
values) that writes values (broadcast to the selected slice) at those positions along the
length axis. A hook is removed when the call returns, even after an error.
"""

import contextlib
import re

import torch

from lab.corpus import batch

_SITE = re.compile(
    r"^(embed|final|(attn_in|pattern|attn|mlp_in|neurons|mlp|resid)\.(\d+)"
    r"|head\.(\d+)\.(\d+))$"
)


def sites(model, heads: bool = True, pattern: bool = False) -> list[str]:
    """Every site of the model in the order the forward reaches it."""
    out = ["embed"]
    for b in range(len(model.blocks)):
        out.append(f"attn_in.{b}")
        if pattern:
            out.append(f"pattern.{b}")
        if heads:
            out += [f"head.{b}.{j}" for j in range(model.blocks[b].attention.heads)]
        out += [f"attn.{b}", f"mlp_in.{b}", f"neurons.{b}", f"mlp.{b}", f"resid.{b}"]
    return out + ["final"]


def _parse(model, site: str):
    m = _SITE.match(site)
    if not m:
        raise ValueError(f"unknown site {site!r}; see lab.interp.sites(model)")
    if m.group(1) in ("embed", "final"):
        return m.group(1), None, None
    if m.group(4) is not None:
        b, j = int(m.group(4)), int(m.group(5))
        if b >= len(model.blocks) or j >= model.blocks[b].attention.heads:
            raise ValueError(
                f"site {site!r}: the model has {len(model.blocks)} blocks of "
                f"{model.blocks[0].attention.heads} heads"
            )
        return "head", b, j
    b = int(m.group(3))
    if b >= len(model.blocks):
        raise ValueError(f"site {site!r}: the model has {len(model.blocks)} blocks")
    return m.group(2), b, None


def _pattern(attention, x):
    q, k = attention.split(attention.query(x)), attention.split(attention.key(x))
    T = x.shape[1]
    scores = (q @ k.transpose(-2, -1) / attention.head_d**0.5).masked_fill(
        attention.future[:T, :T], float("-inf")
    )
    return scores.softmax(dim=-1)


def _apply(patch, t):
    if callable(patch):
        new = patch(t)
    else:
        positions, values = patch
        new = t.clone()
        new[:, positions] = values
    if new.shape != t.shape:
        raise ValueError(
            f"a patch returned shape {tuple(new.shape)} for a site of shape {tuple(t.shape)}"
        )
    return new


def _patcher(patch):
    return lambda t: _apply(patch, t)


def hook(model, site: str, fn):
    """Register fn(tensor) -> tensor or None on a site; returns a handle (.remove()). None
    keeps the value.
    """
    kind, b, j = _parse(model, site)
    if kind == "pattern":
        att = model.blocks[b].attention

        def read(_m, args):
            fn(_pattern(att, args[0]))

        return att.register_forward_pre_hook(read)
    if kind == "head":
        att = model.blocks[b].attention
        lo, hi = j * att.head_d, (j + 1) * att.head_d

        def pre_head(_m, args):
            z = args[0]
            part = z[..., lo:hi]
            new = fn(part)
            if new is None:
                return None
            if new.shape != part.shape:
                raise ValueError(
                    f"a patch returned shape {tuple(new.shape)} "
                    f"for a site of shape {tuple(part.shape)}"
                )
            z = z.clone()
            z[..., lo:hi] = new
            return (z,)

        return att.out.register_forward_pre_hook(pre_head)
    if kind == "embed":

        def pre_embed(_m, args):
            new = fn(args[0])
            return None if new is None else (new,)

        return model.blocks[0].register_forward_pre_hook(pre_embed)
    module = {
        "final": lambda: model.norm,
        "attn_in": lambda: model.blocks[b].norm1,
        "attn": lambda: model.blocks[b].attention,
        "mlp_in": lambda: model.blocks[b].norm2,
        "neurons": lambda: model.blocks[b].feed_forward[1],
        "mlp": lambda: model.blocks[b].feed_forward,
        "resid": lambda: model.blocks[b],
    }[kind]()

    def post(_m, _args, out):
        return fn(out)

    return module.register_forward_hook(post)


@contextlib.contextmanager
def hooks(model, fns: dict):
    """Context manager: fns {site: fn(tensor) -> tensor or None} registered for the duration
    of the block.
    """
    handles = []
    try:
        for site, fn in fns.items():
            handles.append(hook(model, site, fn))
        yield
    finally:
        for h in handles:
            h.remove()


def run_with_cache(model, ids, sites=None):
    """(logits, {site: tensor}) for every site asked (default: all but patterns), with no
    gradient.
    """
    wanted = list(sites) if sites is not None else globals()["sites"](model)
    cache = {}

    def keep(name):
        def fn(t):
            cache[name] = t.detach().clone()

        return fn

    with torch.no_grad(), hooks(model, {s: keep(s) for s in wanted}):
        logits = model(ids)
    return logits, cache


def run_with_patch(model, ids, patches: dict, grad: bool = False):
    """Logits with each site in patches replaced: {site: fn(tensor) -> tensor} or {site:
    (positions, values)}.
    """
    for site in patches:
        if site.startswith("pattern."):
            raise ValueError(
                f"{site!r} is read only: patch the head's values (head.l.j) "
                "or its input instead"
            )
    fns = {site: _patcher(p) for site, p in patches.items()}
    with torch.set_grad_enabled(grad), hooks(model, fns):
        return model(ids)


def collect(
    model,
    data,
    site: str,
    windows: int = 1024,
    block_size=None,
    batch_size: int = 16,
    seed: int = 1,
):
    """Activations of one site over random windows of a token tensor: (acts (windows*T, dim),
    ids (windows, T)).

    Row i of acts is position i % T of window i // T, so a context never crosses a window.
    One torch.randint draw per batch from a generator seeded with seed (lab.corpus.batch);
    the global random state is left alone.
    """
    T = block_size or model.cfg.block_size
    g = torch.Generator().manual_seed(seed)
    acts, ids = [], []
    left = windows
    while left > 0:
        x, _ = batch(data, T, min(batch_size, left), g)
        _, cache = run_with_cache(model, x, [site])
        a = cache[site]
        if a.dim() != 3:
            raise ValueError(
                f"collect reads sites of shape (B, T, dim), and {site!r} has {a.dim()} axes"
            )
        acts.append(a.reshape(-1, a.shape[-1]))
        ids.append(x)
        left -= x.shape[0]
    return torch.cat(acts), torch.cat(ids)


def site_mean(model, data, site: str, windows: int = 256, block_size=None, seed: int = 1):
    """The mean of a site over random windows, per position: (T, dim), for mean ablation."""
    T = block_size or model.cfg.block_size
    acts, _ = collect(model, data, site, windows, T, seed=seed)
    return acts.view(windows, T, -1).mean(0)


def logit_lens(model, resid):
    """The final norm and the head applied to a residual stream (B, T, d) -> logits (B, T,
    n_v).
    """
    with torch.no_grad():
        return model.head(model.norm(resid))


def logit_difference(logits, right: int, wrong: int, position: int = -1) -> float:
    """The right token's logit minus the wrong one's at a position, averaged over the batch: a
    patching metric.
    """
    return (logits[:, position, right] - logits[:, position, wrong]).mean().item()


def head_output(model, block: int, head: int, z):
    """A head's share of attn.block from its mixed values z (B, T, d_h): z @ W_O[:, j
    d_h:(j+1) d_h]^T.
    """
    att = model.blocks[block].attention
    w = att.out.weight[:, head * att.head_d : (head + 1) * att.head_d]
    return z @ w.T


def direct_logit_attribution(
    model, ids, token: int, position: int = -1, heads: bool = True
) -> dict:
    """Each component's share of one logit, through the final norm with its scale frozen at
    this input.

    The final LayerNorm is (x - mean(x)) / std(x) * g + b, linear in x once std(x) is held
    fixed: a component c of the residual stream contributes ((c - mean(c)) / std(x) * g) .
    W_U[token], and b . W_U[token] is the bias term. The shares of embed, attn.l and mlp.l,
    with the bias, sum to the logit (key "total"; "logit" is the model's own).
    """
    n = len(model.blocks)
    want = (
        ["embed", "final"] + [f"attn.{b}" for b in range(n)] + [f"mlp.{b}" for b in range(n)]
    )
    if heads:
        want += [
            f"head.{b}.{j}" for b in range(n) for j in range(model.blocks[b].attention.heads)
        ]
    logits, cache = run_with_cache(model, ids, want)
    x = cache["embed"][:, position] + sum(
        cache[f"attn.{b}"][:, position] + cache[f"mlp.{b}"][:, position] for b in range(n)
    )
    norm = model.norm
    std = (x.var(-1, unbiased=False, keepdim=True) + norm.eps).sqrt()
    u = model.head.weight[token].detach()

    def share(c):
        return (
            (((c - c.mean(-1, keepdim=True)) / std * norm.weight.detach()) @ u).mean().item()
        )

    out = {"embed": share(cache["embed"][:, position])}
    for b in range(n):
        out[f"attn.{b}"] = share(cache[f"attn.{b}"][:, position])
        if heads:
            for j in range(model.blocks[b].attention.heads):
                z = cache[f"head.{b}.{j}"][:, position]
                out[f"head.{b}.{j}"] = share(head_output(model, b, j, z).detach())
        out[f"mlp.{b}"] = share(cache[f"mlp.{b}"][:, position])
    out["bias"] = (norm.bias.detach() @ u).item()
    out["total"] = (
        out["embed"] + out["bias"] + sum(out[f"attn.{b}"] + out[f"mlp.{b}"] for b in range(n))
    )
    out["logit"] = logits[:, position, token].mean().item()
    return out


def patch_sweep(model, clean_ids, corrupt_ids, metric, sites=None, noising: bool = False):
    """metric(logits) -> float after each (site, position) patch: a tensor (len(sites), T).

    Denoising (the default) runs the corrupted prompt with one clean activation written in;
    noising runs the clean prompt with one corrupted activation. Both prompts must have the
    same shape, so positions line up.
    """
    if clean_ids.shape != corrupt_ids.shape:
        raise ValueError(
            f"clean {tuple(clean_ids.shape)} and corrupted {tuple(corrupt_ids.shape)} "
            "prompts must have "
            "the same shape for their positions to line up"
        )
    wanted = (
        list(sites) if sites is not None else [f"resid.{b}" for b in range(len(model.blocks))]
    )
    source, target = (corrupt_ids, clean_ids) if noising else (clean_ids, corrupt_ids)
    _, cache = run_with_cache(model, source, wanted)
    T = clean_ids.shape[1]
    out = torch.zeros(len(wanted), T)
    for i, site in enumerate(wanted):
        for t in range(T):
            vals = cache[site][:, t]
            out[i, t] = metric(
                run_with_patch(model, target, {site: ([t], vals.unsqueeze(1))})
            )
    return out
