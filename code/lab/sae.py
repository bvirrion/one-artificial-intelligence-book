"""Sparse autoencoders on the activations of lab.gpt.GPT (Book 17 ch. 6).

An SAE writes an activation x (d numbers) as a sparse sum of m learned directions, m > d:

    f = encode(x)    m codes, most of them 0
    x' = decode(f)   = f @ W_dec + b_dec, the rows of W_dec of unit norm

It works in a normalised space, (x - mean) / scale with the mean and scale of its training
data kept in the module, so that it takes and returns raw activations and can be spliced into
the model in place of the site it was trained on. Two kinds of sparsity:

    TopK (k given)    keep the k largest pre-activations, ReLU them, zero the rest
    L1 (l1 given)     ReLU of every pre-activation, plus l1 * sum(f) in the loss

train_sae initialises the encoder as the transpose of the decoder unless told otherwise
(tied=False), and renormalises the decoder rows after every step. No global random state is
used; every draw comes from a generator seeded with `seed`.
"""

import torch
import torch.nn.functional as F
from torch import nn

from lab.corpus import batch
from lab.interp import collect, hook, run_with_patch, site_mean


class SAE(nn.Module):
    def __init__(self, d: int, m: int, k=None, l1=None):
        super().__init__()
        if (k is None) == (l1 is None):
            raise ValueError("give exactly one of k (TopK) and l1 (L1 penalty)")
        self.d, self.m, self.k, self.l1 = d, m, k, l1
        self.W_enc = nn.Parameter(torch.zeros(d, m))
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.W_dec = nn.Parameter(torch.zeros(m, d))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("scale", torch.ones(()))

    def pre(self, x):
        """Pre-activations (..., m) of raw activations x (..., d)."""
        return ((x - self.mean) / self.scale - self.b_dec) @ self.W_enc + self.b_enc

    def encode(self, x):
        """The codes f (..., m) of raw activations x (..., d)."""
        pre = self.pre(x)
        if self.k is None:
            return F.relu(pre)
        top = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, top.indices, F.relu(top.values))

    def decode(self, f):
        """Raw activations (..., d) from codes f (..., m)."""
        return (f @ self.W_dec + self.b_dec) * self.scale + self.mean

    def forward(self, x):
        """(reconstruction, codes) of raw activations x."""
        f = self.encode(x)
        return self.decode(f), f


def train_sae(x, m: int, k=None, l1=None, steps: int = 3000, lr: float = 2e-3,
              batch_size: int = 2048, seed: int = 1, tied: bool = True) -> SAE:
    """Train an SAE on raw activations x (n, d). The loss is the squared error in the
    normalised space (mean squared norm 1), plus l1 * sum(f) for an L1 SAE. Adam; the decoder
    rows are set to unit norm after every step. Returns the SAE in eval mode, with `.history`,
    a list of (step, normalised squared error, mean L0) every 100 steps.
    """
    n, d = x.shape
    sae = SAE(d, m, k=k, l1=l1)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        sae.mean.copy_(x.mean(0))
        sae.scale.copy_((x - sae.mean).pow(2).sum(1).mean().sqrt())
        sae.W_dec.copy_(F.normalize(torch.randn(m, d, generator=g), dim=1))
        if tied:
            sae.W_enc.copy_(sae.W_dec.T)
        else:
            sae.W_enc.copy_(torch.randn(d, m, generator=g) / d**0.5)
    xn = (x - sae.mean) / sae.scale
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    sae.history = []
    for step in range(steps):
        xb = xn[torch.randint(0, n, (batch_size,), generator=g)]
        pre = (xb - sae.b_dec) @ sae.W_enc + sae.b_enc
        if k is None:
            f = F.relu(pre)
        else:
            top = pre.topk(k, dim=-1)
            f = torch.zeros_like(pre).scatter(-1, top.indices, F.relu(top.values))
        err = (f @ sae.W_dec + sae.b_dec - xb).pow(2).sum(1).mean()
        loss = err + (l1 * f.sum(1).mean() if l1 is not None else 0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae.W_dec.copy_(F.normalize(sae.W_dec, dim=1))
        if step % 100 == 0 or step == steps - 1:
            sae.history.append((step, err.item(), (f > 0).float().sum(1).mean().item()))
    return sae.eval()


def splice(model, site: str, sae: SAE):
    """Replace a site's activations by the SAE's reconstruction; returns a handle."""
    return hook(model, site, lambda t: sae(t)[0])


@torch.no_grad()
def _loss(model, data, windows: int, seed: int, patches=None) -> float:
    T = model.cfg.block_size
    x, y = batch(data, T, windows, torch.Generator().manual_seed(seed))
    logits = run_with_patch(model, x, patches or {})
    return F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()


@torch.no_grad()
def sae_report(sae: SAE, x, model=None, site=None, data=None, windows: int = 64,
               seed: int = 2) -> dict:
    """How good a dictionary is, on activations x (n, d):

        l0      mean number of nonzero codes per activation
        fvu     fraction of variance unexplained, sum |x - x'|^2 / sum |x - mean(x)|^2
        dead    share of the m features that are 0 on every row of x

    With model, site and data (a 1-D token tensor) also the language-model loss on `windows`
    windows drawn with `seed`: loss_clean, loss_spliced (site replaced by the reconstruction),
    loss_ablated (site replaced by its per-position mean, lab.interp.site_mean), and
    loss_recovered = (ablated - spliced) / (ablated - clean).
    """
    rec, f = sae(x)
    out = {
        "l0": (f > 0).float().sum(1).mean().item(),
        "fvu": ((x - rec).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item(),
        "dead": ((f > 0).sum(0) == 0).float().mean().item(),
    }
    if model is not None:
        mean = site_mean(model, data, site, seed=seed + 1)
        clean = _loss(model, data, windows, seed)
        spliced = _loss(model, data, windows, seed, {site: lambda t: sae(t)[0]})
        ablate = {site: lambda t: mean[: t.shape[1]].expand_as(t)}
        ablated = _loss(model, data, windows, seed, ablate)
        out.update(loss_clean=clean, loss_spliced=spliced, loss_ablated=ablated,
                   loss_recovered=(ablated - spliced) / (ablated - clean))
    return out


@torch.no_grad()
def feature_contexts(sae: SAE, model, tok, data, site: str, feature: int, n: int = 10,
                     band: str = "top", windows: int = 256, seed: int = 1,
                     before: int = 12) -> list:
    """n contexts of one feature on `windows` windows of data (a 1-D token tensor), as
    (activation, text) pairs, text = the `before` tokens before and, in brackets, the token.

    band picks among the positions where the feature fires: "top" the strongest, "middle"
    those around the median firing value, "low" the weakest, "random" a random draw (seeded).
    Contexts never cross a window. Fewer than n come back if the feature fires less often.
    """
    acts, ids = collect(model, data, site, windows, seed=seed)
    f = sae.encode(acts)[:, feature]
    rows = (f > 0).nonzero().flatten()
    order = rows[f[rows].argsort(descending=True)]
    if band == "top":
        pick = order[:n]
    elif band == "low":
        pick = order.flip(0)[:n]
    elif band == "middle":
        lo = max(0, len(order) // 2 - n // 2)
        pick = order[lo : lo + n]
    elif band == "random":
        g = torch.Generator().manual_seed(seed)
        pick = order[torch.randperm(len(order), generator=g)[:n]]
    else:
        raise ValueError(f"band must be top, middle, low or random, not {band!r}")
    T = ids.shape[1]
    out = []
    for r in pick.tolist():
        w, p = divmod(r, T)
        left = tok.decode(ids[w, max(0, p - before) : p].tolist())
        out.append((f[r].item(), f"{left}[{tok.decode([int(ids[w, p])])}]"))
    return out
