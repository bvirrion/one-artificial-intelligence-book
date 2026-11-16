"""Exercise 8: s07's two graphs, with one more feature on each atom: the size of the
smallest ring through it. The same network, the same weights, then reads them apart."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gnn  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lab import molgraphs  # noqa: E402


def smallest_ring(g):
    """For each atom, the shortest cycle through it: remove one of its bonds at a time and
    measure the way round."""
    out = np.zeros(g.n)
    d_all = []
    for k, (a, b, _) in enumerate(g.bonds):
        d = molgraphs._distances(g.n, np.delete(g.bonds, k, 0))[a, b] + 1
        d_all.append((a, b, d))
    for a, b, d in d_all:
        for v in (a, b):
            if d <= g.n and (out[v] == 0 or d < out[v]):
                out[v] = d
    return out


six = molgraphs.Graph(["C"] * 6, [(i, (i + 1) % 6, 1) for i in range(6)])
two = molgraphs.Graph(["C"] * 6, [(0, 1, 1), (1, 2, 1), (0, 2, 1), (3, 4, 1), (4, 5, 1),
                                  (3, 5, 1)])
torch.manual_seed(0)
net = gnn.Net("mp", molgraphs.FEATURES + 1, 16, 4, layers=3)
for name, g in (("one ring of six", six), ("two rings of three", two)):
    x, e, b = molgraphs.batch([g])
    x = torch.cat([x, torch.tensor(smallest_ring(g), dtype=torch.float32)[:, None]], 1)
    with torch.no_grad():
        out = net(x, e, b, 1)[0]
    print(f"{name:18s}: smallest ring {smallest_ring(g)[0]:.0f}; outputs "
          + " ".join(f"{v:.4f}" for v in out))
