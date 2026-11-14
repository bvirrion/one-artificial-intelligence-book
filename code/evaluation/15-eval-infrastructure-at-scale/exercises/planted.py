"""Exercise 5 and the weekend problem: regressions planted at checkpoint 800 (its weights
perturbed by noise of 0.15 and 0.3 standard deviations), seen by the full matrix and by the
cheap signal of four suites."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import mean_ci  # noqa: E402
from lab.harness import run  # noqa: E402
from matrix import checkpoints, load, suites  # noqa: E402

cells, cheap, paths = suites(), [0, 7, 14, 21], checkpoints()


def scores(m):
    items = [list(run(s, m, cache=False).per_item().values()) for s in cells]
    return (mean_ci(np.concatenate(items)),
            mean_ci(np.concatenate([items[i] for i in cheap])))


print("checkpoint      full matrix (2,000 items)  cheap signal (200 items)")
for c, path in enumerate(paths):
    full, quick = scores(load(path))
    print(f"{100 * (c + 1):10d}      {full.fmt()}       {quick.fmt()}")
for noise in (0.15, 0.3):
    m, g = load(paths[7]), torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in m.model.parameters():
            p.add_(noise * p.std() * torch.randn(p.shape, generator=g))
    full, quick = scores(m)
    print(f"800, noise {noise:.2f}  {full.fmt()}       {quick.fmt()}")
