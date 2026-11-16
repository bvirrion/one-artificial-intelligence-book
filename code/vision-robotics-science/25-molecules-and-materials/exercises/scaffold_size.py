"""Exercise 7: the scaffold split's test molecules grouped by how many training molecules
share their ring count and size, with the network's error in each group."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import mols  # noqa: E402
import numpy as np  # noqa: E402
import runs  # noqa: E402
from lab import molgraphs  # noqa: E402

graphs, gap = runs.data()
train, test = runs.splits()["scaffold"]
key = [(molgraphs.ring_count(g), g.n) for g in graphs]
count = {}
for i in train:
    count[key[i]] = count.get(key[i], 0) + 1
error = np.abs(mols.predict(runs.trained("scaffold"), [graphs[i] for i in test]) - gap[test])
share = np.array([count.get(key[i], 0) for i in test])
for lo, hi in ((0, 1), (1, 50), (50, 200), (200, 10**6)):
    inside = (share >= lo) & (share < hi)
    label = f"{lo} to {hi - 1}" if hi < 10**6 else f"{lo} or more"
    if inside.any():
        print(f"training molecules alike {label:12s}: {inside.sum():4d} test molecules, "
              f"error {error[inside].mean():.3f}")
