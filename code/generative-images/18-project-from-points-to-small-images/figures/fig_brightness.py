"""Histograms of each image's mean pixel value: test images and the samples of each model."""
import csv

import torch
from _common import OUT
from s01_acceptance import reference
from s04_images import images
from s06_symptom import unit
from s08_fix import fixed
from s09_flow import flow
from s10_acceptance_run import mutant

sets = {"test": reference()}
for name, run in (("copied", images), ("mutant", mutant), ("rescaled", fixed), ("flow", flow)):
    sets[name] = unit(run()[1])
edges = torch.linspace(0, 0.8, 33)
with open(OUT / "brightness.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["centre", *sets])
    shares = {k: torch.histogram(v.mean((1, 2, 3)).double(), edges.double())[0] / len(v)
              for k, v in sets.items()}
    for i in range(32):
        w.writerow([f"{float(edges[i] + edges[i + 1]) / 2:.4f}",
                    *(f"{float(s[i]):.4f}" for s in shares.values())])
    for k, v in sets.items():
        print(f"{k}: mean {float(v.mean()):.4f}")
