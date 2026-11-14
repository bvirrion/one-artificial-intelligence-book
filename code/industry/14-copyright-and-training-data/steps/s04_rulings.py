"""The rulings, as the courts stated them: each sorted by the question it answers and the
side it favoured, with its court; then which of them binds a court in another case."""
import csv
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
AS_OF = date(2026, 11, 13)
QUESTIONS = ["acquisition", "training", "model", "outputs", "cmi"]
SIDES = ["defendant", "plaintiff", "mixed"]
CIRCUIT = {"N.D. Cal.": "9th", "C.D. Cal.": "9th", "9th Cir.": "9th",       # 28 U.S.C. 41
           "S.D.N.Y.": "2d", "D. Del.": "3d", "3d Cir.": "3d"}
APPEAL = {"9th Cir.", "3d Cir."}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def matrix(rulings, when=AS_OF):
    """Counts of rulings by question and side, as of a day."""
    return Counter((r["question"], r["for"]) for r in rulings
                   if date.fromisoformat(r["date"]) <= when)


rulings, cases = load("rulings.csv"), load("cases.csv")
proceeding = {c["id"]: c["into"] or c["id"] for c in cases}
m = matrix(rulings)
print("question      for defendant  for plaintiff  mixed  appellate")
for q in QUESTIONS:
    up = sum(r["question"] == q and r["court"] in APPEAL for r in rulings)
    d, p, x = (m[q, side] for side in SIDES)
    print(f"{q:13} {d:13d}  {p:13d}  {x:5d}  {up:9d}")
held = {proceeding[r["case"]] for r in rulings}
print(f"total {len(rulings)} rulings in {len(held)} proceedings;",
      f"{sum(r['court'] in APPEAL for r in rulings)} by a court of appeals")
for q in QUESTIONS:
    print(f"\n{q}:")
    for r in rulings:
        if r["question"] == q:
            side = r["for"][:3]
            print(f"  {r['date']}  {r['case']:10} {r['court']:16} {side}  {r['holding']}")
open_cases = [c for c in cases if not c["into"] and c["status"] == "pending"]
for r in rulings:
    if r["court"] in APPEAL:
        circuit = CIRCUIT[r["court"]]
        bound = [c["id"] for c in open_cases if CIRCUIT.get(c["court"]) == circuit]
        print(f"\n{r['court']} {r['date']} binds the district courts of its circuit;"
              f" pending proceedings there: {len(bound)}")
