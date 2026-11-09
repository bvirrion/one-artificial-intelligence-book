import copy

import torch
import torch.nn.functional as F
from lab.base_model import base_model, decay_groups, full_loss
from lab.corpus import batch, load_corpus
from lab.quant import matrices

model, tok = base_model()
corpus = load_corpus("base")
val = corpus.val[:65_537]  # 512 windows of 128, as in chapter 3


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


def finetune(model, masks, steps=300, lr=3e-4, seed=5):
    """Train on, in place, with AdamW at a fixed small rate; pruned weights are set back to 0 after every step."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(decay_groups(model, 0.01), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x, y = batch(corpus.train, 128, 8, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for name, p in matrices(model):
                p.mul_(masks[name])


torch.set_num_threads(1)
print("seed  50% pruned, fine-tuned  unpruned, fine-tuned  difference")
for seed in (6,):  # seed 5 is the previous two steps
    pruned, masks = prune(model, 0.5)
    dense, ones = prune(model, 0.0)
    finetune(pruned, masks, seed=seed)
    finetune(dense, ones, seed=seed)
    a, b = full_loss(pruned, val), full_loss(dense, val)
    print(f"{seed:4d}  {a:22.4f}  {b:20.4f}  {a - b:+10.4f}")
