"""One new wave, 10 points of it, and what MAML and the pretrained net predict before and after one step on them."""
import numpy as np
import torch
from common import load, write_rows

ns = load("s11_first_order")
nets = {"maml": ns["maml"](3000), "pretrained": ns["pretrain"](3000)}
x, y, more = ns["tasks"](1, 10, np.random.default_rng(7))
grid = np.linspace(-5, 5, 101)[None, :, None]
xg, yg = more(grid)
rows = []
curves = {}
for name, theta in nets.items():
    for steps in (0, 1):
        params = ns["adapt"](theta, x, y, 0.01, steps, create_graph=False)
        with torch.no_grad():
            curves[f"{name}{steps}"] = ns["forward"](params, xg)[0, :, 0].numpy()
write_rows("maml.csv", ["x", "truth", *curves], [[grid[0, i, 0], float(yg[0, i, 0]), *(c[i] for c in curves.values())]
                                                  for i in range(grid.shape[1])])
write_rows("maml_points.csv", ["x", "y"], [[float(a), float(b)] for a, b in zip(x[0, :, 0], y[0, :, 0], strict=True)])
for k, c in curves.items():
    print(f"{k}: error on the wave {np.mean((c - yg[0, :, 0].numpy()) ** 2):.3f}")
