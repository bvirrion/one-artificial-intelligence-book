"""2,500 samples of seed 0 from the collapsing set-up of s03 and from the recipe of s10."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s03_collapse import Z, train  # noqa: E402
from s10_acceptance_run import RECIPE  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
probe = torch.randn(2500, Z, generator=torch.Generator().manual_seed(9))
for name, kw in (("collapsed", {}), ("recipe", RECIPE["and R1, batch 1024"])):
    G = train(0, **kw)
    with torch.no_grad():
        x = G(probe)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y"])
        w.writerows([[f"{a:.4f}", f"{b:.4f}"] for a, b in x.tolist()])
print("written: collapsed.csv, recipe.csv")
