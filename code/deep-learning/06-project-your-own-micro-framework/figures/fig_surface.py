"""The decision surface on the generated spirals: a grid of probabilities and the test points."""
import csv
from pathlib import Path

import numpy as np
from lab.micro import SGD, Linear, ReLU, Sequential, Tensor, cross_entropy, log_softmax, manual_seed

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/06-project-your-own-micro-framework"


def spirals(n, noise, seed):
    rng = np.random.default_rng(seed)
    t = np.sqrt(rng.uniform(0.02, 1.0, n)) * 3 * np.pi
    label = rng.integers(0, 2, n)
    sign = 2 * label - 1
    xy = np.stack([sign * t * np.cos(t), sign * t * np.sin(t)], axis=1) / 10
    return xy + rng.normal(0, noise, xy.shape), label


x, y = spirals(600, 0.02, 0)
test_x, test_y = spirals(600, 0.02, 1)
manual_seed(0)
model = Sequential(Linear(2, 64), ReLU(), Linear(64, 64), ReLU(), Linear(64, 2))
opt = SGD(model.parameters(), lr=0.3)
for _ in range(3001):
    loss = cross_entropy(model(Tensor(x)), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
axis = np.linspace(-1.1, 1.1, 56)
grid = np.array([[a, b] for b in axis for a in axis])
p = np.exp(log_softmax(model(Tensor(grid))).data[:, 1])
with (OUT / "surface.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "p"])
    for (a, b), q in zip(grid, p, strict=True):
        w.writerow([f"{a:.4f}", f"{b:.4f}", f"{q:.4f}"])
with (OUT / "points.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "label"])
    for (a, b), c in zip(test_x[:200], test_y[:200], strict=True):
        w.writerow([f"{a:.4f}", f"{b:.4f}", int(c)])
