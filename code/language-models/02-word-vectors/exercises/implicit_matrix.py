"""Exercise 7: do skip-gram's scores approach PMI minus ln k, as the proof says? Uses the vectors saved by s07."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from lab.runcache import cache_dir
from shared import cooccurrences, pmi_cells

sgns = torch.load(cache_dir() / "lm02-sgns.pt", weights_only=False)
W, D = sgns["word"].numpy(), sgns["context"].numpy()
C = cooccurrences()
r, c, pmi = pmi_cells(C)
counts = C.tocoo().data
K = 5
for floor in (1, 10, 100, 1000):
    keep = counts >= floor
    dots = (W[r[keep]] * D[c[keep]]).sum(1)
    target = pmi[keep] - np.log(K)
    print(f"cells with count >= {floor:4d}: {keep.sum():8d}, correlation {np.corrcoef(dots, target)[0, 1]:.3f}, "
          f"mean score {dots.mean():6.3f}, mean PMI - ln k {target.mean():6.3f}")
if len(sys.argv) > 1:
    rng = np.random.default_rng(0)
    keep = np.flatnonzero(counts >= 100)
    pick = rng.choice(keep, 400, replace=False)
    with open(Path(sys.argv[1]), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "dot"])
        for i in pick:
            writer.writerow([f"{pmi[i] - np.log(K):.3f}", f"{float(W[r[i]] @ D[c[i]]):.3f}"])
