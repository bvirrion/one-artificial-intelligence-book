"""Over-smoothing on s05's graph. First the propagation alone, P^k x with P the GCN's
D^-1/2 (A + I) D^-1/2 and no weights: how much of the features is left outside P's top
eigenvector, and how well the class means of the labelled nodes still classify. Then GCNs
of 2, 8 and 32 trained layers, without and with residual connections."""
import gnn
import torch
from lab.molgraphs import scatter_sum

x, edges, label, known, rest = gnn.communities()
n, (e, w) = len(x), gnn.gcn_weights(edges, len(x))
top = scatter_sum(torch.ones(e.shape[1]), e[1], n).sqrt()          # P's top eigenvector
top = top / top.norm()
outside = lambda h: (h - top[:, None] * (top @ h)[None]).norm()    # noqa: E731
h = x
for k in range(65):
    if k in (0, 1, 2, 4, 8, 16, 32, 64):
        means = torch.stack([h[known[label[known] == c]].mean(0) for c in range(3)])
        guess = torch.cdist(h, means).argmin(1)
        print(f"P^{k:<2d} x: left outside the top eigenvector {outside(h) / outside(x):.4f}, "
              f"nearest class mean {(guess == label)[rest].float().mean():5.1%}")
    h = scatter_sum(w[:, None] * h[e[0]], e[1], n)
for residual in (False, True):
    for layers in (2, 8, 32):
        torch.manual_seed(0)                        # the same starting weights in every run
        net = gnn.Net("gcn", 3, 32, 3, layers, residual=residual)
        accuracy = gnn.train_nodes(net, x, edges, label, known, rest)
        print(f"{'residual' if residual else 'plain':8s} GCN, {layers:2d} layers: accuracy "
              f"{accuracy:5.1%}")
