"""A graph of 99,999 nodes in three communities, 1,000 labelled nodes in each. Full-batch
training of two layers 256 wide is estimated first, and refused over the cap of 1.5 GB;
then neighbour sampling trains the same network on batches of 128 labelled nodes, with 5
sampled neighbours per node per layer."""
import time

import gnn
import numpy as np
import torch
from torch import nn

CAP, WIDTH = 1.5e9, 256
x, edges, label, known, rest = gnn.communities(n=99_999, labelled=1000)
need = 2 * edges.shape[1] * WIDTH * 4 * 2          # 2 layers; messages kept for backward
print(f"{len(x):,} nodes, {edges.shape[1] // 2:,} edges; full batch needs about "
      f"{need / 1e9:.1f} GB for its messages alone")
if need > CAP:
    print(f"over the cap of {CAP / 1e9:.1f} GB: full-batch training not run")
sample, rng = gnn.sampler(edges, len(x)), np.random.default_rng(0)
torch.manual_seed(0)
net = gnn.Net("mp", 3, WIDTH, 3, layers=2, how="mean")
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
begin, largest = time.perf_counter(), 0
for _ in range(400):
    batch = rng.choice(known, 128, replace=False)
    nodes, e, at = gnn.subgraph(sample, batch, (5, 5), rng)
    largest = max(largest, len(nodes))
    loss = nn.functional.cross_entropy(net(x[nodes], e)[at], label[batch])
    opt.zero_grad()
    loss.backward()
    opt.step()
test = rng.choice(rest, 2000, replace=False)
with torch.no_grad():
    nodes, e, at = gnn.subgraph(sample, test, (5, 5), rng)
    right = (net(x[nodes], e)[at].argmax(1) == label[test]).float().mean()
seconds = time.perf_counter() - begin
print(f"sampled: 400 batches in {seconds:.0f} s, at most {largest:,} nodes in a batch")
print(f"accuracy on 2,000 unlabelled nodes {right:.1%}")
