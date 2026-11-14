"""Directions in a residual stream (Book 17 ch. 2): activation probes, control tasks,
projecting out and steering.

An activation probe is a linear classifier on frozen activations. fit_probe keeps the fit
(lab.probe.linear_probe returns only an accuracy): the standardisation, the weights and,
for a binary probe, one unit direction in the activations' own coordinates, so the
direction can be projected out of the model or added to it. Every fit is full-batch Adam
from zero weights, so it takes no seed: the same activations give the same probe.

Hooks come from lab.interp, so a site is any of lab.interp.sites(model); remove a handle
with .remove().
"""

from dataclasses import dataclass

import torch
from torch import nn

from lab.interp import hook


@dataclass
class Probe:
    """A fitted softmax probe. weight (k, dim) and bias (k,) act on standardised x: (x - mean)
    / spread.
    """

    weight: torch.Tensor
    bias: torch.Tensor
    mean: torch.Tensor
    spread: torch.Tensor

    def logits(self, x):
        return ((x.flatten(1).float() - self.mean) / self.spread) @ self.weight.T + self.bias

    def predict(self, x):
        return self.logits(x).argmax(1)

    def accuracy(self, x, y) -> float:
        return (self.predict(x) == y).float().mean().item()

    def score(self, x):
        """Binary probes: the class-1 minus class-0 logit, one number per row (positive =
        class 1).
        """
        z = self.logits(x)
        return z[:, 1] - z[:, 0]

    @property
    def direction(self):
        """Binary probes: the unit vector in raw activation space along which score grows
        fastest.
        """
        if self.weight.shape[0] != 2:
            raise ValueError(
                "direction is defined for a binary probe; use directions for k classes"
            )
        w = (self.weight[1] - self.weight[0]) / self.spread
        return w / w.norm()

    @property
    def directions(self):
        """Every class's weight row mapped back to raw activation space, unit length: (k,
        dim).
        """
        w = self.weight / self.spread
        return w / w.norm(dim=1, keepdim=True)


def fit_probe(x, y, steps: int = 400, lr: float = 0.01, weight_decay: float = 1e-3) -> Probe:
    """Softmax regression on frozen activations (n, dim) with integer labels (n,), as
    lab.probe.linear_probe fits it.
    """
    x = x.flatten(1).float()
    mean, spread = x.mean(0), x.std(0) + 1e-6
    xs = (x - mean) / spread
    layer = nn.Linear(xs.shape[1], int(y.max()) + 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    optimiser = torch.optim.Adam(layer.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        optimiser.zero_grad()
        nn.functional.cross_entropy(layer(xs), y).backward()
        optimiser.step()
    return Probe(layer.weight.detach().clone(), layer.bias.detach().clone(), mean, spread)


def control_labels(token_ids, n_classes: int, seed: int = 0):
    """Hewitt and Liang's control task: each token type gets a random fixed label, so a probe
    can only memorise types.

    token_ids (n,) are the tokens at the probed positions; returns labels (n,) in
    range(n_classes), the same for every occurrence of a type, drawn from a generator
    seeded with seed.
    """
    g = torch.Generator().manual_seed(seed)
    table = torch.randint(0, n_classes, (int(token_ids.max()) + 1,), generator=g)
    return table[token_ids]


def selectivity(accuracy: float, control_accuracy: float) -> float:
    """Probe accuracy on the task minus accuracy on its control task."""
    return accuracy - control_accuracy


def orthonormal(directions):
    """An orthonormal basis (r, dim) of the span of directions (dim,) or (k, dim), by QR."""
    d = directions.reshape(-1, directions.shape[-1]).float()
    q, r = torch.linalg.qr(d.T)
    keep = r.diagonal().abs() > 1e-6 * r.diagonal().abs().max()
    return q[:, keep].T


def project_out(x, directions, mean=None):
    """x (..., dim) with its component along each direction removed; with mean (dim,),
    replaced by the mean's.
    """
    q = orthonormal(directions)
    out = x - (x @ q.T) @ q
    if mean is not None:
        out = out + (mean @ q.T) @ q
    return out


def ablate_direction(model, site: str, directions, mean=None):
    """Directional ablation: project the directions out of a site at every position, on every
    forward.
    """
    return hook(model, site, lambda t: project_out(t, directions, mean))


def steer(model, site: str, direction, alpha: float, positions=None):
    """Activation steering: add alpha * direction at a site, at every position or at the
    listed positions only.
    """
    v = direction.float()

    def add(t):
        t = t.clone()
        if positions is None:
            t += alpha * v
        else:
            t[:, positions] += alpha * v
        return t

    return hook(model, site, add)
