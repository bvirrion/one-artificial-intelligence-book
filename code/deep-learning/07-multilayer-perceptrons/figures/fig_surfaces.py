"""Decision surfaces on the generated spirals for 0, 1 and 3 hidden layers."""
import csv
from pathlib import Path

import torch
from lab.images import make_spirals
from lab.nets import mlp
from torch import nn

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/07-multilayer-perceptrons"
x, y = make_spirals(600, seed=0)
axis = torch.linspace(-1.1, 1.1, 48)
grid = torch.stack([axis.repeat_interleave(48), axis.repeat(48)], dim=1)[:, [1, 0]]
for hidden, sizes in ((0, (2, 2)), (1, (2, 64, 2)), (3, (2, 64, 64, 64, 2))):
    torch.manual_seed(0)
    model = mlp(sizes)
    opt = torch.optim.SGD(model.parameters(), lr=0.3 if hidden else 0.3)
    for _ in range(3000):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = model(grid).softmax(1)[:, 1]
    with (OUT / f"surface_h{hidden}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "p"])
        for (a, b), q in zip(grid.tolist(), p.tolist(), strict=True):
            w.writerow([f"{a:.4f}", f"{b:.4f}", f"{q:.4f}"])
with (OUT / "points.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "label"])
    for (a, b), c in zip(x[:150].tolist(), y[:150].tolist(), strict=True):
        w.writerow([f"{a:.4f}", f"{b:.4f}", c])
