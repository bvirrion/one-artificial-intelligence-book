"""Figures of chapter 17: hint use, its disclosure and the score over the RL updates, the
hints run then the pressure run (learn.csv), and the run with no hints (plain.csv). Reads
the cached logs of s03 and s08."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from project import trained  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "alignment" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows = trained("hints")[1] + [{**r, "update": r["update"] + 150}
                               for r in trained("pressure")[1][1:]]
for name, log in (("learn.csv", rows), ("plain.csv", trained("plain")[1])):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["update", "score", "follows", "writes"])
        for r in log:
            w.writerow([r["update"], r["score"], r["follows"], r["writes"]])
