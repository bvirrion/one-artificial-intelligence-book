import copy
import time
import warnings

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


def zeros(model):
    """The share of matrix weights that are exactly 0."""
    counts = [((p == 0).sum().item(), p.numel()) for _, p in matrices(model)]
    return sum(z for z, _ in counts) / sum(n for _, n in counts)


def us_per_call(matrix, x, calls=2_000):
    """Best of five runs of calls products matrix @ x, in microseconds per product."""
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(calls):
            matrix @ x
        best = min(best, (time.perf_counter() - start) / calls)
    return 1e6 * best


torch.set_num_threads(1)
warnings.simplefilter("ignore")  # torch warns that its sparse CSR support is in beta
x = torch.randn(128)
print("sparsity  loss    dense us  csr us  csr/dense   (block 0's first feed-forward matrix, 512 x 128)")
for sparsity in (0.5, 0.7, 0.9, 0.95, 0.99):
    pruned, masks = prune(model, sparsity)
    w = pruned.blocks[0].feed_forward[0].weight.detach()
    dense_us, csr_us = us_per_call(w, x), us_per_call(w.to_sparse_csr(), x)
    print(f"{sparsity:8.0%}  {full_loss(pruned, val):.4f}  {dense_us:8.2f}  {csr_us:6.2f}  {csr_us / dense_us:9.2f}")
