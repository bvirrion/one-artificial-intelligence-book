"""Weekend problem: the over-smoothing rate. For s05's graph and for a generated grid of
20 x 20 substations with 30 long lines, the second eigenvalue of P = D^-1/2 (A + I) D^-1/2
and the measured shrinking, per round, of the part of P^k x outside P's top eigenvector,
from k = 16 to k = 48; then the grid with no long line and with 100."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import gnn  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lab.molgraphs import scatter_sum  # noqa: E402


def grid(side=20, lines=30, seed=0):
    rng, n = np.random.default_rng(seed), side * side
    i, j = [], []
    for r in range(side):
        for c in range(side):
            k = r * side + c
            if c + 1 < side:
                i.append(k)
                j.append(k + 1)
            if r + 1 < side:
                i.append(k)
                j.append(k + side)
    a, b = rng.integers(0, n, lines), rng.integers(0, n, lines)
    i, j = np.r_[i, a[a != b]], np.r_[j, b[a != b]]
    return torch.tensor(np.stack([np.r_[i, j], np.r_[j, i]])), n


def rate(edges, n, seed=0):
    e, w = gnn.gcn_weights(edges, n)
    dense = torch.zeros(n, n, dtype=torch.float64).index_put_((e[1], e[0]), w.double(),
                                                              accumulate=True)
    second = float(torch.linalg.eigvalsh(dense)[-2])
    top = scatter_sum(torch.ones(e.shape[1]), e[1], n).double().sqrt()
    top = top / top.norm()
    h = torch.tensor(np.random.default_rng(seed).normal(0, 1, (n, 3)))
    sizes = {}
    for k in range(49):
        sizes[k] = float((h - top[:, None] * (top @ h)[None]).norm())
        h = scatter_sum(w.double()[:, None] * h[e[0]], e[1], n)
    return second, (sizes[48] / sizes[16]) ** (1 / 32)


x, edges, *_ = gnn.communities()
for name, (e, n) in (("communities", (edges, len(x))), ("grid", grid())):
    second, measured = rate(e, n)
    print(f"{name:11s}: second eigenvalue {second:.4f}, measured shrinking per round "
          f"{measured:.4f}; rounds to shrink by 10: {np.log(10) / -np.log(second):.0f}")
for lines in (0, 100):
    second, measured = rate(*grid(lines=lines))
    print(f"grid, {lines:3d} long lines: second eigenvalue {second:.4f}, measured {measured:.4f}; "
          f"rounds to shrink by 10: {np.log(10) / -np.log(second):.0f}")
