"""600 points of the ring at six steps of the forward chain (s01) and of the reverse chain
(s07, the trained model of s06), one CSV per process with columns step, x, y."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_forward import RING, forward_chain  # noqa: E402
from s06_train import trained  # noqa: E402
from s07_sample import sample  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
g = torch.Generator().manual_seed(2)
forward = forward_chain(RING.sample(600, g), g, keep=(0, 50, 100, 250, 500, 1000))
_, reverse = sample(trained(), 600, g, keep=(700, 300, 200, 100, 50, 0))
for name, seen in (("forward", forward), ("reverse", reverse)):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "x", "y"])
        for k, x in seen.items():
            w.writerows([[k, f"{a:.4f}", f"{b:.4f}"] for a, b in x.tolist()])
print("steps: forward", list(forward), "reverse", list(reverse))
