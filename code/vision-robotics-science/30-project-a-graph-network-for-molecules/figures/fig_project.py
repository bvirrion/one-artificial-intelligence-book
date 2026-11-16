"""Chapter 30's chart data, from the cached runs: test error by model and split with the
seeds' range (mae.csv), the ablations (ablation.csv), and error by number of rings on the
scaffold test set (rings.csv)."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import qm9  # noqa: E402
import runs  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


rows = []
for k, split in enumerate(("random", "scaffold")):
    row = [k, split, f"{runs.errors(runs.baseline(split), split).mean():.4f}"]
    for change in ({}, {"geo": True}):
        m = [runs.errors(runs.network(split, s, **change), split).mean() for s in range(5)]
        row += [f"{np.mean(m):.4f}", f"{min(m):.4f}", f"{max(m):.4f}"]
    rows.append(row)
write("mae.csv", ["x", "split", "trees", "graph", "graph_low", "graph_high", "geo", "geo_low",
                  "geo_high"], rows)

rows = []
for k, (name, change) in enumerate((("default", {}), ("1 layer", {"layers": 1}),
                                    ("2 layers", {"layers": 2}), ("6 layers", {"layers": 6}),
                                    ("mean", {"how": "mean"}), ("max", {"how": "max"}),
                                    ("sum pool", {"pool": "sum"}),
                                    ("mean pool", {"pool": "mean"}))):
    m = [runs.errors(runs.network("scaffold", s, **change), "scaffold").mean() for s in range(3)]
    rows.append([k, name, f"{np.mean(m):.4f}", f"{min(m):.4f}", f"{max(m):.4f}"])
write("ablation.csv", ["x", "name", "mae", "low", "high"], rows)

mols = qm9.load()
test = qm9.split("scaffold")[2]
ring = np.array([qm9.rings(mols[i]) for i in test])
trees = runs.errors(runs.baseline("scaffold"), "scaffold")
net = np.mean([runs.errors(runs.network("scaffold", s), "scaffold") for s in range(5)], 0)
geo = np.mean([runs.errors(runs.network("scaffold", s, geo=True), "scaffold")
               for s in range(5)], 0)
write("rings.csv", ["rings", "count", "trees", "graph", "graph3d"],
      [[v, int((ring == v).sum()), f"{trees[ring == v].mean():.4f}",
        f"{net[ring == v].mean():.4f}", f"{geo[ring == v].mean():.4f}"] for v in sorted(set(ring))])
