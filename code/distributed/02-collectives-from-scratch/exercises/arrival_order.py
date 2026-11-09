"""Exercise 5: the same four tensors added in every order in which they could arrive at rank 0."""
import itertools

import torch

N, WORLD = 250_000, 4
inputs = [torch.randn(N, generator=torch.Generator().manual_seed(r)) for r in range(WORLD)]
sums = {}
for order in itertools.permutations(range(WORLD)):
    total = inputs[order[0]].clone()
    for r in order[1:]:
        total = total + inputs[r]
    sums[order] = total
ranked = sums[tuple(range(WORLD))]
distinct = {tuple(t.view(torch.int32).tolist()) for t in sums.values()}
diff = max((t - ranked).abs().max().item() for t in sums.values())
differ = max((t != ranked).sum().item() for t in sums.values())
print(f"{len(sums)} orders, {len(distinct)} distinct results")
print(f"elements that differ from the rank-order sum, at most: {differ:,} of {N:,}")
print(f"largest difference from the rank-order sum: {diff:.3g}")
print(f"largest magnitude of the sum: {ranked.abs().max().item():.3g}")
