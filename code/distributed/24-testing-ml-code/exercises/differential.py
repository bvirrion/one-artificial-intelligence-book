"""Exercise 7: a differential test against attention written from scratch, one head at a time, sharing nothing with
the module but its weights. Does it catch "heads split wrongly", which s03's reference missed?"""
import math

import _path  # noqa: F401
import torch
from kit import CFG, MUTANTS, mutate
from lab import gpt


def by_hand(att, x):
    B, T, d = x.shape
    h = CFG.heads
    hd = d // h
    q, k, v = x @ att.query.weight.T, x @ att.key.weight.T, x @ att.value.weight.T
    out = torch.zeros_like(x)
    for b in range(B):
        for head in range(h):
            cols = slice(head * hd, (head + 1) * hd)
            for t in range(T):
                w = torch.softmax(q[b, t, cols] @ k[b, :t + 1, cols].T / math.sqrt(hd), dim=0)
                out[b, t, cols] = w @ v[b, :t + 1, cols]
    return out @ att.out.weight.T


for name, module in [("original", gpt)] + [(m[0], mutate(m[1], m[2], m[3])) for m in MUTANTS if m[1] is gpt]:
    torch.manual_seed(0)
    att = module.GPT(CFG).blocks[0].attention
    x = torch.randn(2, CFG.block_size, CFG.d, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        same = torch.allclose(att(x), by_hand(att, x), atol=1e-5)
    print(f"{name:29s} {'agrees' if same else 'differs'}")
