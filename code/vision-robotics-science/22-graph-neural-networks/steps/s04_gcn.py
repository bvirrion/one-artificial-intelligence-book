"""The graph convolution of Kipf and Welling, H' = relu(D^-1/2 (A + I) D^-1/2 H W): the layer
written as message passing with a weight on each bond, checked against the matrix product,
and three layers of it trained on the gap."""
import gnn
import numpy as np
import torch
from lab import molgraphs

torch.manual_seed(0)
g = molgraphs.make_molecule(118)
x, e, _ = molgraphs.batch([g])
layer = gnn.GCNLayer(molgraphs.FEATURES, 8)
a = torch.tensor(molgraphs.adjacency(g), dtype=torch.float32) + torch.eye(g.n)
d = a.sum(1).rsqrt()
with torch.no_grad():
    dense = torch.relu((d[:, None] * a * d[None]) @ layer.lin(x))
    gap = (layer(x, e) - dense).abs().max()
print(f"as messages and as matrices: largest difference {gap:.1e}")
edges, w = gnn.gcn_weights(e, g.n)
into = (edges[1] == 1).nonzero()[:, 0]
print("messages into atom 1:", "  ".join(f"from {int(edges[0][k])}, weight {float(w[k]):.3f}"
                                         for k in into))
train, y = molgraphs.make_dataset(2000, 0)
test, y_test = molgraphs.make_dataset(500, 1)
torch.manual_seed(0)
net = gnn.fit(gnn.Net("gcn", molgraphs.FEATURES, 64, 1, layers=3), train, y, steps=2000)
print(f"three GCN layers, test error {np.abs(gnn.predict(net, test) - y_test).mean():.3f}")
