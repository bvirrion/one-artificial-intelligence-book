"""Exact data for chapter 16's chart: every typed cell of the six cards, placed at its item (x)
and card (y), one file per state: results, described only, says not run, absent."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name
ITEMS = ["content", "jailbreak", "bio", "chem", "radnuc", "cyber", "autonomy", "deception",
         "external", "framework"]
FILES = {"R": "results.csv", "D": "described.csv", "N": "notrun.csv", "A": "absent.csv"}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def main():
    cards = [c["card"] for c in load("cards.csv")]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {s: [] for s in FILES}
    for x in load("card_coverage.csv"):
        y = len(cards) - 1 - cards.index(x["card"])          # first card on top
        rows[x["state"]].append((ITEMS.index(x["item"]), y, x["heading"]))
    for s, name in FILES.items():
        with (OUT / name).open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["x", "y", "heading"])
            w.writerows(sorted(rows[s]))
    with (OUT / "headed.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["x", "y"])
        w.writerows(sorted((x, y) for r in rows.values() for x, y, h in r if h == "1"))


if __name__ == "__main__":
    main()
