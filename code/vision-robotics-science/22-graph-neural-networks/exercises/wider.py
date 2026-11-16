"""Exercise 4: the tree task of s10 at depth 3 with layers 64, 256 and 1,024 wide."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gnn  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

depth = 3
x_test, e_test, y_test, root_test = gnn.trees(1000, depth, 10 ** 6)
for width in (64, 256, 1024):
    torch.manual_seed(0)
    net = gnn.Net("mp", 2 ** (depth + 1), width, 2 ** depth, layers=depth)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for step in range(1000):
        x, e, y, root = gnn.trees(128, depth, step)
        loss = nn.functional.cross_entropy(net(x, e)[root], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        right = (net(x_test, e_test)[root_test].argmax(1) == y_test).float().mean()
    print(f"width {width:5d}: accuracy {right:5.1%}")
