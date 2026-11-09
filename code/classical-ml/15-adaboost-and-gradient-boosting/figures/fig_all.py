"""Figures: AdaBoost's errors and bound, weight on flipped rows, boundaries after 1, 10, 100 stumps, learning rates."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps"))
OUT = ROOT.parents[2] / "figdata/classical-ml/15-adaboost-and-gradient-boosting"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
from s01_stump import predict_stump, stump  # noqa: E402
from s02_by_hand import adaboost, score  # noqa: E402
from s03_rounds import disc  # noqa: E402
from s06_residuals import friedman  # noqa: E402
from s09_rates import test_curve  # noqa: E402


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([round(float(v), 5) for v in row])


Xa, ya = disc(1000, 0)
Xb, yb = disc(5000, 1)
rules, alphas, errors = adaboost(Xa, ya, 400)
bound = np.cumprod(2 * np.sqrt(errors * (1 - errors)))
Fa, Fb, rows = np.zeros(len(ya)), np.zeros(len(yb)), []
for t in range(400):
    Fa += alphas[t] * predict_stump(rules[t], Xa)
    Fb += alphas[t] * predict_stump(rules[t], Xb)
    rows.append((t + 1, np.mean(np.sign(Fa) != ya), np.mean(np.sign(Fb) != yb), bound[t]))
write("adaboost.csv", ["t", "train", "test", "bound"], rows)

side = np.linspace(-1, 1, 101)
gx, gy = np.meshgrid(side, side)
grid = np.c_[gx.ravel(), gy.ravel()]
for t in (1, 10, 100):
    sign = np.sign(score(rules[:t], alphas[:t], grid))
    write(f"boundary_{t}.csv", ["x", "y", "c"], zip(grid[:, 0], grid[:, 1], sign, strict=True))

flipped = np.random.default_rng(2).random(len(ya)) < 0.1
yn = np.where(flipped, -ya, ya)
w = np.ones(len(yn)) / len(yn)
rows = []
for r in range(1, 1001):
    rule = stump(Xa, yn, w)
    alpha = 0.5 * np.log((1 - rule[0]) / rule[0])
    w = w * np.exp(-alpha * yn * predict_stump(rule, Xa))
    w = w / w.sum()
    rows.append((r, w[flipped].sum(), flipped.mean()))
write("flipped.csv", ["t", "share", "rows"], rows)

Xa, ya = friedman(2000, 0)
Xb, yb = friedman(2000, 1)
curves = [test_curve(Xa, ya, Xb, yb, rate, 2000) for rate in (1.0, 0.3, 0.1, 0.03)]
write("rates.csv", ["t", "r1", "r03", "r01", "r003"], [(t + 1, *(c[t] for c in curves)) for t in range(0, 2000, 5)])
