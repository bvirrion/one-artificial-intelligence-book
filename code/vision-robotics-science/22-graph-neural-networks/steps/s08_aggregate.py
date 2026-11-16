"""Sum, mean or max: stars of a centre and 2 to 7 leaves, every node alike, to be sorted into
fewer than 5 leaves or more. A mean or a max of identical neighbours is the same however
many there are; a sum counts them. Each aggregator is used in the layers and the readout."""
import gnn
import numpy as np
import torch
from lab import molgraphs


def star(leaves):
    return molgraphs.Graph(["C"] * (leaves + 1), [(0, k, 1) for k in range(1, leaves + 1)])


graphs = [star(k) for k in range(2, 8)] * 20
label = torch.tensor([float(g.n - 1 >= 5) for g in graphs])
x, e, b = molgraphs.batch(graphs)
x = torch.ones(len(x), 1)                           # nothing but the graph's shape
for how in ("sum", "mean", "max"):
    torch.manual_seed(0)
    net = gnn.Net("mp", 1, 16, 1, layers=2, how=how, pool=how)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(300):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            net(x, e, b, len(graphs))[:, 0], label)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = net(x, e, b, len(graphs))[:, 0]
    right = ((out > 0).float() == label).float().mean()
    distinct = len(np.unique(out[:6].numpy().round(5)))
    print(f"{how:4s}: accuracy {right:.0%}; distinct outputs for the six stars: {distinct}")
