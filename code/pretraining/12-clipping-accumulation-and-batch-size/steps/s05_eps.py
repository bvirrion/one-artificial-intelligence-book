import copy

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from torch import nn

corpus = load_corpus("base")
G2 = GPTConfig(corpus.tok.vocab_size, d=48, heads=4, layers=2, block_size=64)
torch.manual_seed(1)
start = GPT(G2)
g = torch.Generator().manual_seed(0)
steps = [batch(corpus.train, G2.block_size, 16, g) for _ in range(5)]


def updates(scale, eps, clip=None, kind=torch.optim.AdamW):
    """Five steps of Adam or AdamW (weight decay 0.1 either way) from the same start and batches, with every
    gradient multiplied by scale; the change of every weight, flattened."""
    model = copy.deepcopy(start)
    opt = kind(param_groups(model, 0.1), lr=1e-3, eps=eps)
    for x, y in steps:
        opt.zero_grad()
        (F.cross_entropy(model(x).flatten(0, 1), y.flatten()) * scale).backward()
        if clip:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
    return torch.cat([(p - q).flatten() for p, q in zip(model.parameters(), start.parameters(), strict=True)])


print("five steps, every gradient times 8 against times 1: size of the change of the update, relative")
for label, kw in (("AdamW, eps 1e-8", {"eps": 1e-8}), ("AdamW, eps 1e-12", {"eps": 1e-12}),
                  ("AdamW, eps 0", {"eps": 0.0}), ("AdamW, eps 1e-3", {"eps": 1e-3}),
                  ("Adam, eps 1e-12", {"eps": 1e-12, "kind": torch.optim.Adam}),
                  ("AdamW, eps 1e-12, clip 1", {"eps": 1e-12, "clip": 1.0})):
    a, b = updates(1, **kw), updates(8, **kw)
    print(f"{label:<26}{((b - a).norm() / a.norm()).item():.2e}")
