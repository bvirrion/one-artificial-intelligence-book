"""Figure data for chapter 22: over-smoothing, the part of P^k x outside P's top eigenvector
and the nearest-class-mean accuracy for k = 0 to 64, with the decay the second eigenvalue
predicts; and over-squashing, the tree task's accuracy against depth, as s10."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import gnn  # noqa: E402
import torch  # noqa: E402
from lab.molgraphs import scatter_sum  # noqa: E402
from torch import nn  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


x, edges, label, known, rest = gnn.communities()
n, (e, w) = len(x), gnn.gcn_weights(edges, len(x))
dense = torch.zeros(n, n, dtype=torch.float64).index_put_((e[1], e[0]), w.double(),
                                                          accumulate=True)
second = float(torch.linalg.eigvalsh(dense)[-2])
top = scatter_sum(torch.ones(e.shape[1]), e[1], n).sqrt()
top = top / top.norm()
outside = lambda h: float((h - top[:, None] * (top @ h)[None]).norm())   # noqa: E731
h, rows, base = x, [], outside(x)
for k in range(65):
    means = torch.stack([h[known[label[known] == c]].mean(0) for c in range(3)])
    right = float((torch.cdist(h, means).argmin(1) == label)[rest].float().mean())
    rows.append([k, f"{outside(h) / base:.3e}", f"{right:.3f}"])
    h = scatter_sum(w[:, None] * h[e[0]], e[1], n)
anchor = float(rows[16][1])
for row in rows:
    row.append(f"{anchor * second ** (row[0] - 16):.3e}")
write("smoothing.csv", ["k", "outside", "accuracy", "predicted"], rows)
print(f"second eigenvalue {second:.4f}")

rows = []
for depth in (2, 3, 4):
    x_test, e_test, y_test, root_test = gnn.trees(1000, depth, 10 ** 6)
    torch.manual_seed(0)
    net = gnn.Net("mp", 2 ** (depth + 1), 64, 2 ** depth, layers=depth)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for step in range(1000):
        xb, eb, yb, root = gnn.trees(128, depth, step)
        loss = nn.functional.cross_entropy(net(xb, eb)[root], yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        right = float((net(x_test, e_test)[root_test].argmax(1) == y_test).float().mean())
    rows.append([depth, f"{right:.3f}", f"{1 / 2 ** depth:.4f}"])
write("squashing.csv", ["depth", "accuracy", "chance"], rows)
