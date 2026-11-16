"""Exercise 5: neighbour sampling on s11's graph with 2, 5 and 10 neighbours per node per
layer: nodes per batch, time and accuracy."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import time  # noqa: E402

import gnn  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

x, edges, label, known, rest = gnn.communities(n=99_999, labelled=1000)
sample = gnn.sampler(edges, len(x))
for fanout in (2, 5, 10):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    net = gnn.Net("mp", 3, 256, 3, layers=2, how="mean")
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    begin, sizes = time.perf_counter(), []
    for _ in range(400):
        batch = rng.choice(known, 128, replace=False)
        nodes, e, at = gnn.subgraph(sample, batch, (fanout, fanout), rng)
        sizes.append(len(nodes))
        loss = nn.functional.cross_entropy(net(x[nodes], e)[at], label[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    seconds = time.perf_counter() - begin
    test = rng.choice(rest, 2000, replace=False)
    with torch.no_grad():
        nodes, e, at = gnn.subgraph(sample, test, (fanout, fanout), rng)
        right = (net(x[nodes], e)[at].argmax(1) == label[test]).float().mean()
    print(f"fanout {fanout:2d}: {np.mean(sizes):6,.0f} nodes a batch, {seconds:3.0f} s, "
          f"accuracy {right:.1%}")
