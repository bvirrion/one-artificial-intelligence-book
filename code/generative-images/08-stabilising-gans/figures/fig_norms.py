"""Gradient norms of each critic of s03-s06 on the lines between ring and turned ring: quantiles."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s03_critic import clip, data, gradient_norms, train_critic, turned  # noqa: E402
from s05_gp import gradient_penalty  # noqa: E402
from s06_sn import normalised  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
critics = [("clip 0.01", train_critic(clip(0.01))), ("clip 0.1", train_critic(clip(0.1))),
           ("penalty", train_critic(penalty=gradient_penalty)),
           ("spectral", train_critic(layers=normalised()).eval())]
g = torch.Generator().manual_seed(1)
x, y = data(4096, g), turned(4096, g)
with open(OUT / "norms.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i", "name", "q05", "q25", "q50", "q75", "q95"])
    for i, (name, critic) in enumerate(critics):
        norms = gradient_norms(critic, x, y, g)
        qs = torch.quantile(norms, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]))
        w.writerow([i, name, *(f"{q:.5f}" for q in qs.tolist())])
print("written", OUT / "norms.csv")
