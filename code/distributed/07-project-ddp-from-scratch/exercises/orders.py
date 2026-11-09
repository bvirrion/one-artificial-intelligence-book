"""Exercise 4: one step's four slice gradients, added at rank 0 in every order of arrival."""
from itertools import permutations

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split

tok, tokens = load_sample()
train_data, _ = split(tokens)
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=32, block_size=32)


def gradient(x, y):
    model.zero_grad()
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


grads = [gradient(*global_batch(train_data, torch.Generator().manual_seed(2), 4, 8, 32, r)) for r in range(4)]
whole = gradient(*global_batch(train_data, torch.Generator().manual_seed(2), 1, 32, 32, 0))
sums = {}
for order in permutations((1, 2, 3)):
    total = grads[0].clone()  # rank 0's own gradient first, then the peers in this order
    for r in order:
        total += grads[r]
    sums[order] = total / 4
reference = sums[(1, 2, 3)]
for order, mean in sums.items():
    print(f"peers in order {order}: differs from rank order in {(mean != reference).sum().item():5d} of "
          f"{mean.numel():,} values, by at most {(mean - reference).abs().max().item():.1e}")
print(f"distinct results: {len({m.numpy().tobytes() for m in sums.values()})} of 6 orders")
print(f"rank order against one process on all 32 windows: {(reference != whole).sum().item():,} values differ, "
      f"by at most {(reference - whole).abs().max().item():.1e}")
