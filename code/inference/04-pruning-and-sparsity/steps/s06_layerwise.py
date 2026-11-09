import copy

import torch
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import matrices

model, tok = base_model()
val = load_corpus("base").val[:65_537]  # 512 windows of 128, as in chapter 3


def prune(model, sparsity):
    """A copy with the smallest share `sparsity` of all matrix weights, by magnitude, set to 0; and the masks."""
    out = copy.deepcopy(model)
    weights = torch.cat([p.detach().abs().flatten() for _, p in matrices(out)])
    threshold = weights.kthvalue(int(sparsity * len(weights))).values if sparsity > 0 else -1.0
    masks = {}
    with torch.no_grad():
        for name, p in matrices(out):
            masks[name] = p.abs() > threshold
            p.mul_(masks[name])
    return out, masks


def zeros(model, layers=None):
    """The share of matrix weights that are exactly 0."""
    counts = [((p == 0).sum().item(), p.numel()) for _, p in matrices(model, layers)]
    return sum(z for z, _ in counts) / sum(n for _, n in counts)


def prune_each(model, sparsity):
    """The same share removed from every matrix separately, each with its own threshold."""
    out = copy.deepcopy(model)
    with torch.no_grad():
        for _, p in matrices(out):
            threshold = p.abs().flatten().kthvalue(int(sparsity * p.numel())).values
            p.mul_(p.abs() > threshold)
    return out


parts = ["token.", "position.", "attention.", "feed_forward.", "head."]
print("sparsity  global  each matrix   zeros per part under the global threshold")
for sparsity in (0.5, 0.7, 0.9):
    pruned, masks = prune(model, sparsity)
    shares = " ".join(f"{part[:-1]} {zeros(pruned, [part]):.0%}" for part in parts)
    each = full_loss(prune_each(model, sparsity), val)
    print(f"{sparsity:8.0%}  {full_loss(pruned, val):.4f}  {each:.4f}       {shares}")
