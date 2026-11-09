"""Chapter 16's synthetic copy task: k random tokens, then the same k again and again, so that every token from
position k on equals the one k places back. A model that can see k - 1 positions back predicts them all."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.gpt import GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn import build  # noqa: E402

VOCAB, T = 16, 32


def batch(k, size, generator):
    """(size, T + 1) sequences of period k."""
    first = torch.randint(VOCAB, (size, k), generator=generator)
    return first.repeat(1, (T + 1) // k + 1)[:, : T + 1]


def accuracy(window, k, seed=0, steps=600, layers=2, groups=2):
    """Train a tiny model on period-k sequences; return its accuracy on the predictable tokens of fresh ones."""
    cfg = GPTConfig(VOCAB, 32, 2, layers, T)
    torch.manual_seed(seed)
    model = build(cfg, groups=groups, window=window)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        x = batch(k, 32, g)
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = batch(k, 256, torch.Generator().manual_seed(10_000 + seed))
    with torch.no_grad():
        right = model(x[:, :-1]).argmax(-1) == x[:, 1:]
    return right[:, k - 1 :].float().mean().item()
