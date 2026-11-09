"""Figures: error against trees, the max_features trade, importances two ways, a forest beyond its data."""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps"))
OUT = ROOT.parents[2] / "figdata/classical-ml/14-bagging-and-random-forests"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
from s01_one_tree import table  # noqa: E402
from s03_bagging import bag  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([round(float(v), 4) for v in row])


def text(step):
    return (ROOT / "outputs" / f"{step}.txt").read_text(encoding="utf8")


Xa, Xb, ya, yb = table()
fitted, drawn = bag(Xa, ya, 200, max_features=4)
test_votes = np.cumsum([t.predict(Xb) for t in fitted], axis=0)
oob_votes, oob_counts = np.zeros(len(ya)), np.zeros(len(ya))
rows = []
for b, (tree, picked) in enumerate(zip(fitted, drawn, strict=True), 1):
    out = np.ones(len(ya), bool)
    out[picked] = False
    oob_votes[out] += tree.predict(Xa[out])
    oob_counts[out] += 1
    seen = oob_counts > 0
    oob = np.mean((oob_votes[seen] / oob_counts[seen] > 0.5) != ya[seen])
    rows.append((b, np.mean((test_votes[b - 1] / b > 0.5) != yb), oob))
single = 1 - DecisionTreeClassifier(random_state=0).fit(Xa, ya).score(Xb, yb)
write("trees.csv", ["trees", "test", "oob", "single"], [(*r, single) for r in rows])

found = re.findall(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$", text("s05_max_features"), re.M)
write("max_features.csv", ["m", "tree", "rho", "forest"], found)

imp = dict(re.findall(r"^  (.+?)\s+([\d.]+)$", text("s08_impurity_importance"), re.M))
perm = dict(re.findall(r"^  (.+?)\s+(-?[\d.]+) \+- [\d.]+$", text("s09_permutation"), re.M))
order = ["strong", "medium", "weak", "coin with signal", "noise, continuous", "noise, coin"]
write("importance.csv", ["k", "impurity", "permutation"], [(k, imp[n], perm[n]) for k, n in enumerate(order)])

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 500)
y = 2 * x + rng.normal(0, 1, 500)
forest = RandomForestRegressor(n_estimators=200, random_state=0).fit(x[:, None], y)
line = LinearRegression().fit(x[:, None], y)
grid = np.linspace(0, 20, 201)[:, None]
write("beyond.csv", ["x", "forest", "line"], zip(grid[:, 0], forest.predict(grid), line.predict(grid), strict=True))
write("beyond_points.csv", ["x", "y"], zip(x[:150], y[:150], strict=True))
