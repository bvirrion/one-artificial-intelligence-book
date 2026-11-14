"""Evaluations by third parties that the evaluators published, as their own pages list them:
who evaluated whose model, when, and whether the developer took part."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("third_party.csv")
for r in rows:
    print(f"{r['date']}  {r['evaluator']:17} {r['model'][:30]:30} {r['with_developer']}")
by_dev = Counter((d, r["with_developer"]) for r in rows for d in r["developer"].split(";"))
print(f"\n{len(rows)} reports:", ", ".join(f"{k} {v}" for k, v in
                                        Counter(r["evaluator"] for r in rows).items()))
print(f"{'developer':12} {'with':>5} {'without':>8} {'not stated':>11}")
for d in sorted({d for d, _ in by_dev}, key=lambda d: -sum(by_dev[d, w] for w in
                                                         ("yes", "no", "not stated"))):
    print(f"{d:12} {by_dev[d, 'yes']:5} {by_dev[d, 'no']:8} {by_dev[d, 'not stated']:11}")
print("by year:", dict(sorted(Counter(r["date"][:4] for r in rows).items())))
