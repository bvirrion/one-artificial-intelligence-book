"""Node classification on a generated graph of three communities of 200 nodes: each node's
own features say little about its community, its neighbours say more. 20 labelled nodes
per community; two GCN layers against an MLP on the features alone."""
import gnn
import torch
from torch import nn

x, edges, label, known, rest = gnn.communities()
inside = (label[edges[0]] == label[edges[1]]).float().mean()
print(f"{len(x)} nodes, {edges.shape[1] // 2} edges, {inside:.0%} of them inside a "
      f"community; {len(known)} labelled")


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, x, edges):                    # reads no edge
        return self.net(x)


torch.manual_seed(0)                                # the same starting weights in every run
for name, model in (("MLP", MLP()), ("GCN", gnn.Net("gcn", 3, 32, 3, layers=2))):
    accuracy = gnn.train_nodes(model, x, edges, label, known, rest)
    print(f"{name}: accuracy on the {len(rest)} unlabelled nodes {accuracy:.1%}")
