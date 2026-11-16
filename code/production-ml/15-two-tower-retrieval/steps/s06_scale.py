"""What one training step of the item tower costs as the catalogue grows (chapter 15)."""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
TAU, D, BATCH = 0.05, 32, 512


def step_ms(n, full, repeats=5):
    """The best of `repeats` timings of one step, forward and backward, on 512 examples:
    the item tower over every item (full) or over the batch's positives only."""
    ids = nn.Embedding(n, D)
    tower = nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, D))
    users = torch.randn(BATCH, D, requires_grad=True)
    y = torch.randint(0, n, (BATCH,))
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        v = F.normalize(tower(ids(torch.arange(n) if full else y)), dim=1)
        logits = F.normalize(users, dim=1) @ v.T / TAU
        F.cross_entropy(logits, y if full else torch.arange(BATCH)).backward()
        best = min(best, time.perf_counter() - start)
    return 1e3 * best


print("items     full softmax   in-batch    logits of the full softmax")
for n in (2_000, 10_000, 50_000):
    full, batch = step_ms(n, True), step_ms(n, False)
    print(f"{n:6,d} {full:12.1f} ms {batch:8.1f} ms {BATCH * n * 4 / 2**20:12.0f} MB")
