"""Ch. 6's ground truth: ch. 5's toy model, whose hidden vectors are sums of known feature
directions, the columns of its W. Chapter-local, not lab.

    toy_hidden(samples=100_000, sparsity=0.97) -> (h (samples, 5), x (samples, 20), W (5, 20))
    recovery(sae, W) -> the best cosine of each stored feature's column to a dictionary row
    shrinkage(sae, h, x, W) -> the share of h put back along h, one feature on
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "05-superposition" / "steps"))
from toy import Toy, features, train  # noqa: E402


def toy_hidden(samples=100_000, sparsity=0.97):
    toy = Toy(instances=1, n=20, m=5)
    train(toy, sparsity, 0.9 ** torch.arange(20.0))
    W = toy.W.detach()[0]
    x = features(1, 20, samples, sparsity, torch.Generator().manual_seed(1))[0]
    return x @ W.T, x, W


def recovery(sae, W):
    stored = W[:, W.norm(dim=0) > 0.5]  # the features the toy model keeps
    rows = F.normalize(sae.W_dec.detach(), dim=1)
    return (F.normalize(stored.T, dim=1) @ rows.T).max(1).values


@torch.no_grad()
def shrinkage(sae, h, x, W):
    """On samples with one stored feature on: how much of h the SAE puts back along h, over
    what it outputs when no feature is on, <sae(h) - sae(0), h> / |h|^2. 1: no shrinkage."""
    one = ((x > 0).sum(1) == 1) & (W.norm(dim=0)[x.argmax(1)] > 0.5)
    back = sae(h[one])[0] - sae(torch.zeros(1, h.shape[1]))[0]
    return ((back * h[one]).sum(1) / h[one].pow(2).sum(1)).mean().item()
