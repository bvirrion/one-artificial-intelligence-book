"""Over-squashing: binary trees of depth 2, 3 and 4. Each leaf holds a key and a label; the
root holds one key and must say the label of the leaf with that key. The answer is `depth`
bonds away, among 2^depth leaves, and a network of `depth` layers 64 wide must bring all
of them to the root. Fresh trees for every batch of 128, 1,000 trees to test."""
import gnn
import torch
from torch import nn

for depth in (2, 3, 4):
    x_test, e_test, y_test, root_test = gnn.trees(1000, depth, 10 ** 6)
    torch.manual_seed(0)
    net = gnn.Net("mp", 2 ** (depth + 1), 64, 2 ** depth, layers=depth)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for step in range(1000):
        x, e, y, root = gnn.trees(128, depth, step)
        loss = nn.functional.cross_entropy(net(x, e)[root], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        right = (net(x_test, e_test)[root_test].argmax(1) == y_test).float().mean()
    print(f"depth {depth}, {2 ** depth:2d} leaves: accuracy {right:5.1%}, chance "
          f"{1 / 2 ** depth:5.1%}")
