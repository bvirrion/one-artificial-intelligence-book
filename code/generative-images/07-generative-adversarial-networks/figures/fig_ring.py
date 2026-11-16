"""Samples of both ring setups of s06 at three training times (500 each)."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_1d import mlp, train  # noqa: E402
from s06_ring import SETUPS, Z, ring  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
probe = torch.randn(500, Z, generator=torch.Generator().manual_seed(9))
for tag, (act, width, g_lr) in zip(("tanh", "relu"), SETUPS.values(), strict=True):
    G, D = mlp(Z, 2, width, 0, act), mlp(2, 1, width, 1, act)
    opt = torch.optim.Adam(G.parameters(), lr=g_lr, betas=(0.5, 0.999))
    snaps = {}

    def keep(step, G=G, snaps=snaps):
        if step in (500, 3000, 12000):
            with torch.no_grad():
                snaps[step] = G(probe)

    train(G, D, ring, 12000, z_dim=Z, every=keep, opt_g=opt)
    for step, pts in snaps.items():
        with open(OUT / f"ring_{tag}_{step}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "y"])
            w.writerows([[f"{a:.3f}", f"{b:.3f}"] for a, b in pts.tolist()])
print("written", sorted(p.name for p in OUT.glob("ring_*.csv")))
