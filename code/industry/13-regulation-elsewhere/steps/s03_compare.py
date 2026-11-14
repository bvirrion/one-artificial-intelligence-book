"""Which models each text 'covers', by its number alone: Epoch AI's estimates of training compute
(chapter 4's derived table, CC BY 4.0) against every threshold of s02, conditions ignored."""
import csv
import operator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OPS = {">": operator.gt, ">=": operator.ge}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


models = load("epoch_models.csv")
thresholds = load("thresholds.csv")


def above(t, rows):
    return [m for m in rows if OPS[t["op"]](float(m["compute"]), float(t["flop"]))]


covered = set()
for t in thresholds:
    hit = above(t, models)
    covered |= {m["model"] for m in hit}
    print(f"{t['instrument'][:37]:37} {t['provision'][:22]:22} {len(hit):4d} models")
print(f"covered by at least one text: {len(covered)} of {len(models)}")
