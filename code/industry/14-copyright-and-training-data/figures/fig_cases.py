"""Exact data for chapter 14's two charts: complaints, proceedings and rulings per year; and every
ruling placed on the question it answers, by date, marked by the side it favoured."""
import csv
from collections import Counter
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name
QUESTIONS = ["acquisition", "training", "model", "outputs", "cmi"]
NAMES = {"kadrey": "Kadrey", "github": "GitHub", "andersen": "Andersen", "ross": "ROSS",
         "concord": "Concord", "nyt": "NYT", "bartz": "Bartz", "mdl3143": "MDL class",
         "getty": "Getty", "gema": "GEMA", "ziffdavis": "Ziff Davis"}
APPEAL = {"9th Cir.", "3d Cir."}
GAP = 0.13                      # years between two labels in one column


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def when(s):
    d = date.fromisoformat(s)
    return d.year - 2023 + (d.timetuple().tm_yday - 1) / 365


def write(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases, rulings = load("cases.csv"), load("rulings.csv")
    filed = Counter(int(c["filed"]) for c in cases if c["kind"] == "complaint")
    opened = Counter(int(c["filed"]) for c in cases if not c["into"])
    ruled = Counter(int(r["date"][:4]) for r in rulings)
    write("years.csv", ["x", "complaints", "proceedings", "rulings"],
          [[y - 2020, filed[y], opened[y], ruled[y]] for y in range(2020, 2027)])
    points = {"defendant": [], "plaintiff": [], "mixed": []}
    labels = []
    for q, question in enumerate(QUESTIONS):
        last, seen = -9.0, Counter()
        for r in sorted((r for r in rulings if r["question"] == question), key=lambda r: r["date"]):
            y = when(r["date"])
            points[r["for"]].append([q + 0.07 * seen[r["date"]], f"{y:.4f}"])
            seen[r["date"]] += 1
            last = max(y, last + GAP)
            name = NAMES[r["case"]] + (" (appeal)" if r["court"] in APPEAL else "")
            labels.append([q + 0.16, f"{last:.4f}", name])
    for side, rows in points.items():
        write(f"{side}.csv", ["x", "y"], rows)
    write("labels.csv", ["x", "y", "label"], labels)


if __name__ == "__main__":
    main()
