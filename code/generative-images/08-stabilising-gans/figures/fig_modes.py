"""Modes covered at the end of each ring run of s09, by set-up and seed, and the mean per set-up."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s09_compare_ring import results  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = results()
names = list(dict.fromkeys(r[0] for r in rows))
with open(OUT / "modes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i", "seed", "modes", "quality"])
    for r in rows:
        w.writerow([names.index(r[0]), r[1], r[2][-1], f"{r[3]:.3f}"])
with open(OUT / "modes_mean.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i", "modes", "quality"])
    for i, name in enumerate(names):
        mine = [r for r in rows if r[0] == name]
        w.writerow([i, f"{sum(r[2][-1] for r in mine) / len(mine):.3f}",
                    f"{sum(r[3] for r in mine) / len(mine):.3f}"])
print("set-ups in order:", names)
