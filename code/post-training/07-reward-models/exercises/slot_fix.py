"""Exercise 8: the pair classifier of s03, trained on pairs whose chosen reply sits in a random slot."""
import random

import torch
from lab.gpt import GPT, GPTConfig
from lab.pocket import PocketTokenizer
from lab.rm_trials import chapter_pairs
from torch import nn

tok = PocketTokenizer()
train, held = chapter_pairs(seed=2)
rng = random.Random(2)
rows = []
for p, a, b, prefer_a in train:  # stored chosen first, then put in a random slot with its label
    chosen, rejected = (a, b) if prefer_a else (b, a)
    rows.append((p, chosen, rejected, 1.0) if rng.random() < 0.5 else (p, rejected, chosen, 0.0))
torch.manual_seed(2)
body, head = GPT(GPTConfig(tok.vocab_size, 32, 2, 1, 64)), nn.Linear(32, 1)


def logits(batch):
    seqs = [tok.encode(p + a) + [tok.stop] + tok.encode(b) + [tok.stop] for p, a, b, *_ in batch]
    x = torch.full((len(seqs), max(map(len, seqs))), tok.pad)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
    return head(body.features(x)[torch.arange(len(seqs)), [len(s) - 1 for s in seqs]])[:, 0]


opt, g = torch.optim.AdamW([*body.parameters(), *head.parameters()], lr=2e-3), torch.Generator().manual_seed(2)
for _ in range(1000):
    batch = [rows[i] for i in torch.randint(len(rows), (64,), generator=g).tolist()]
    loss = nn.functional.binary_cross_entropy_with_logits(logits(batch), torch.tensor([r[3] for r in batch]))
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    fresh = (logits(held) > 0) == torch.tensor([bool(p[3]) for p in held])
    swapped = (logits([(p, b, a) for p, a, b, _ in held]) > 0) == torch.tensor([not p[3] for p in held])
print(f"final loss {loss.item():.4f}")
print(f"held-out pairs in the order they were sampled: accuracy {fresh.float().mean():.3f}")
print(f"the same pairs with the two replies swapped: accuracy {swapped.float().mean():.3f}")
