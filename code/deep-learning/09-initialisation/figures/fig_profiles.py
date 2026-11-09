"""Per-layer activation std and gradient norm for tanh stacks at four starts, and histograms."""
import csv
from pathlib import Path

import torch
from lab.nets import init_xavier, mlp
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/09-initialisation"
STARTS = {"small": 0.01, "large": 1.0, "xavier": "x", "gain": "g"}


def build(start):
    torch.manual_seed(0)
    model = mlp((256, *[256] * 20, 10), activation=nn.Tanh)
    if start == "x":
        return init_xavier(model)
    if start == "g":
        return init_xavier(model, gain=5 / 3)
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=start)
            nn.init.zeros_(layer.bias)
    return model


activations, grads = {}, {}
for name, start in STARTS.items():
    model = build(start)
    x, y = torch.randn(1024, 256), torch.randint(0, 10, (1024,))
    h, outs = x, []
    for layer in model:
        h = layer(h)
        if isinstance(layer, nn.Tanh):
            outs.append(h.detach())
    F.cross_entropy(h, y).backward()
    activations[name] = outs
    grads[name] = [m.weight.grad.norm().item() for m in model if isinstance(m, nn.Linear)]

with open(OUT / "stds.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["layer", *STARTS])
    for i in range(20):
        w.writerow([i + 1, *(f"{activations[n][i].std().item():.4g}" for n in STARTS)])
with open(OUT / "grads.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["layer", *STARTS])
    for i in range(21):
        w.writerow([i + 1, *(f"{grads[n][i]:.4g}" for n in STARTS)])
edges = torch.linspace(-1, 1, 41)
with open(OUT / "hists.csv", "w", newline="") as f:
    w = csv.writer(f)
    columns = [f"{n}{k}" for n in ("small", "large", "xavier") for k in (1, 5, 10, 20)]
    w.writerow(["x", *columns])
    rows = []
    for n in ("small", "large", "xavier"):
        for k in (1, 5, 10, 20):
            counts = torch.histc(activations[n][k - 1].clamp(-1, 1), bins=40, min=-1, max=1)
            rows.append(counts / counts.sum())
    for i in range(40):
        w.writerow([f"{edges[i].item():.3f}", *(f"{r[i].item():.4f}" for r in rows)])
    w.writerow(["1.000", *("0.0000" for _ in rows)])
