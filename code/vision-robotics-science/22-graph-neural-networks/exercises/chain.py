"""Exercise 7: the far end of a chain. Every node holds one of four colours; the first node
must say the colour of the last, through all the colours between. Chains of 5 and 9."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gnn  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402


def chains(n, length, seed):
    rng = np.random.default_rng(seed)
    colour = rng.integers(0, 4, (n, length))
    x = np.zeros((n, length, 6), np.float32)
    x[np.arange(n)[:, None], np.arange(length)[None], colour] = 1
    x[:, 0, 4], x[:, -1, 5] = 1, 1                  # which end is which
    off = np.arange(n)[:, None] * length
    i = (off + np.arange(length - 1)[None]).ravel()
    e = torch.tensor(np.stack([np.r_[i, i + 1], np.r_[i + 1, i]]))
    return torch.from_numpy(x.reshape(-1, 6)), e, torch.tensor(colour[:, -1]), off[:, 0]


for length in (5, 9):
    x, e, y, first = chains(2000, length, 0)
    x_test, e_test, y_test, first_test = chains(500, length, 1)
    torch.manual_seed(0)
    net = gnn.Net("mp", 6, 32, 4, layers=length - 1)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(600):
        loss = nn.functional.cross_entropy(net(x, e)[first], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        right = (net(x_test, e_test)[first_test].argmax(1) == y_test).float().mean()
    print(f"chain of {length}: accuracy {right:.1%}, chance 25.0%")
