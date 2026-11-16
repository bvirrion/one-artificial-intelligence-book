"""Exercise 4: the baseline of s03 on fingerprints of radius 0 to 3, on both splits."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import mols  # noqa: E402
import numpy as np  # noqa: E402
import runs  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

graphs, gap = runs.data()
for radius in (0, 1, 2, 3):
    x = np.stack([mols.fingerprint(g, radius=radius) for g in graphs])
    row = f"radius {radius}:"
    for split in ("random", "scaffold"):
        train, test = runs.splits()[split]
        model = HistGradientBoostingRegressor(max_iter=500, random_state=0)
        error = np.abs(model.fit(x[train], gap[train]).predict(x[test]) - gap[test]).mean()
        row += f"  {split} {error:.3f}"
    print(row)
