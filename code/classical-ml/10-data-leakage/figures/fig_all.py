"""Figures of the chapter: reported against honest scores, sensor score by batch distance, the fake AUC."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps"))
sys.path.insert(0, str(ROOT / "exercises"))
OUT = ROOT.parents[2] / "figdata/classical-ml/10-data-leakage"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
from inflation import fake  # noqa: E402
from s01_rentals import HONEST, r2, random_split, rentals  # noqa: E402
from s05_in_time import time_split  # noqa: E402
from s06_sensors import accuracy, sensors  # noqa: E402
from s08_selected import noise, selected_first  # noqa: E402
from s09_pipeline import selected_inside  # noqa: E402
from s11_campaign import auc, campaign  # noqa: E402


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([round(v, 4) if isinstance(v, float) else v for v in row])


frame = rentals()
frame["next_hour"] = frame["count"].shift(-1).fillna(0)
rand, later = random_split(len(frame)), time_split(len(frame))
honest_r2 = r2(frame, HONEST, *later)
X, duration, y = campaign()
cut = 3 * len(y) // 4
SX, Sy, batch = sensors()
order = np.random.default_rng(0).permutation(len(Sy))
c2 = 3 * len(Sy) // 4
NX, Ny = noise()
write("bars.csv", ["id", "reported", "honest"], [
    (1, float(r2(frame, HONEST + ["casual", "registered"], *rand)), float(honest_r2)),
    (2, float(r2(frame, HONEST + ["next_hour"], *rand)), float(honest_r2)),
    (3, float(accuracy(SX, Sy, order[:c2], order[c2:])), float(accuracy(SX, Sy, batch < 5, batch >= 5))),
    (4, float(selected_first(NX, Ny)), float(np.mean([selected_inside(*noise(s)) for s in range(10)]))),
    (5, float(auc(np.c_[X, duration], y, cut)), float(auc(X, y, cut))),
])
by_distance = []
for seed in range(10):
    A, B, which = sensors(seed)
    by_distance.append([float(accuracy(A, B, which < 3, which == b)) for b in range(3, 10)])
write("distance.csv", ["distance", "accuracy"], [
    (d + 1, float(v)) for d, v in enumerate(np.mean(by_distance, axis=0))
])
write("inflation.csv", ["columns", "first", "inside"], [
    (c, fake(100, c), float(np.mean([selected_inside(*noise(s, 100, c)) for s in range(5)])))
    for c in (50, 100, 300, 1000, 3000, 10000)
])
