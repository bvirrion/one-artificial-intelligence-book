"""Exercise: what clipping after every micro-batch does to one update's gradient. From G2's initial weights, eight
micro-batches of two windows: the gradient clipped once, at the end, against the gradient whose running sum is
clipped after each micro-batch, at three thresholds. Their cosine, and each micro-batch's weight in the second."""
import copy

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig

corpus = load_corpus("base")
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
torch.manual_seed(1)
start = GPT(G2)
g = torch.Generator().manual_seed(0)
micro = [batch(corpus.train, G2.block_size, 2, g) for _ in range(8)]


def grads(m):
    return torch.cat([p.grad.flatten() for p in m.parameters()])


parts = []  # each micro-batch's own gradient, divided by 8
for x, y in micro:
    m = copy.deepcopy(start)
    (F.cross_entropy(m(x).flatten(0, 1), y.flatten()) / 8).backward()
    parts.append(grads(m))
print(f"norm of the mean gradient {torch.stack(parts).sum(0).norm():.3f}")
for clip in (0.25, 0.1, 0.05):
    once = torch.stack(parts).sum(0)
    once = once * min(1.0, clip / (once.norm().item() + 1e-6))
    weights, total = [], torch.zeros_like(once)
    for part in parts:  # the running sum, clipped after each micro-batch
        total = total + part
        factor = min(1.0, clip / (total.norm().item() + 1e-6))
        total = total * factor
        weights = [w * factor for w in weights] + [factor]
    cos = (once @ total / (once.norm() * total.norm())).item()
    print(f"clip {clip:.2f}: cosine {cos:.3f}; weight of micro-batches 1 to 8 " + " ".join(f"{w:.2f}" for w in weights))
