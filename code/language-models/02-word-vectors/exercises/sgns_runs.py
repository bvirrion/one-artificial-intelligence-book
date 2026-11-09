"""Exercise 8: is the gap between SVD and skip-gram about the method, or about 10 million pairs? Takes 4 minutes."""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from shared import RELATIONS, ids, scorecard, unit, vocab

sys.stdout.reconfigure(line_buffering=True)
WINDOW, K, D, BATCH, LR, T = 5, 5, 100, 256, 0.05, 1e-3
all_ids = ids[ids >= 0]
freq = np.bincount(all_ids, minlength=len(vocab)) / len(all_ids)


def run(seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    word = torch.nn.Embedding(len(vocab), D, sparse=True)
    context = torch.nn.Embedding(len(vocab), D, sparse=True)
    torch.nn.init.uniform_(word.weight, -0.5 / D, 0.5 / D)
    torch.nn.init.zeros_(context.weight)
    noise = freq**0.75
    noise = rng.choice(len(vocab), size=2_000_000, p=noise / noise.sum())
    kept = all_ids[rng.random(len(all_ids)) < np.minimum(1.0, np.sqrt(T / freq[all_ids]))]
    optimiser = torch.optim.SGD([word.weight, context.weight], lr=LR)
    for step in range(1, steps + 1):
        for group in optimiser.param_groups:
            group["lr"] = LR * max(1 - step / steps, 1e-4)
        at = rng.integers(WINDOW, len(kept) - WINDOW, BATCH)
        gap = rng.integers(1, WINDOW + 1, BATCH) * rng.choice((-1, 1), BATCH)
        c, p = torch.from_numpy(kept[at]), torch.from_numpy(kept[at + gap])
        n = torch.from_numpy(noise[rng.integers(0, len(noise), BATCH * K)].reshape(BATCH, K))
        w = word(c)
        pos, neg = (w * context(p)).sum(-1), (w.unsqueeze(1) * context(n)).sum(-1)
        loss = -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return unit(word.weight.detach().numpy().astype(np.float64))


for seed, steps in ((1, 40_000), (2, 40_000), (3, 40_000), (1, 160_000)):
    X = run(seed, steps)
    cards = [scorecard(X, r) for r in ("plural", "past tense", "symbol")]
    names = ("plural", "past", "symbol")
    parts = "; ".join(f"{r} {c[0]:.3f} (only b {c[2]:.3f})" for r, c in zip(names, cards, strict=True))
    print(f"seed {seed} pairs {steps * BATCH / 1e6:.0f}M: {parts}")
assert RELATIONS
