"""Where each book applies: the keywords mapped to the series' books (our own table, made
from the outline), and the outline's reading paths, joined to the role families."""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PATHS = {  # the outline's reading paths, by the role named there
    "pretraining": [3, 5, 6, 7, 8, 11], "post-training and RL": [3, 4, 5, 9, 11],
    "inference": [3, 5, 7, 10], "kernels": [5, 7, 8, 10], "research infra": [5, 7, 8],
    "evals": [5, 9, 11, 16], "interpretability": [3, 5, 9, 11, 17],
    "safeguards": [5, 9, 11, 16, 18], "applied AI": [5, 11, 16],
    "ML engineer, data scientist": [1, 2, 3, 11, 15]}
FAMILY_PATHS = {
    "research scientist": ["post-training and RL", "interpretability", "safeguards"],
    "research engineer": ["pretraining", "post-training and RL", "evals"],
    "infrastructure and systems": ["inference", "kernels", "research infra"],
    "software engineering": [],
    "applied AI and data science": ["applied AI", "ML engineer, data scientist"]}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def reading(family):
    return sorted({b for p in FAMILY_PATHS[family] for b in PATHS[p]})


by_book = defaultdict(list)
for r in load("keyword_books.csv"):
    for b in r["books"].split(";") if r["books"] else ["-"]:
        by_book[b].append(r["keyword"])
for b in sorted(by_book, key=lambda b: (b == "-", int(b) if b != "-" else 0)):
    name = "no book (a tool)" if b == "-" else f"Book {b}"
    print(f"{name:17}", ", ".join(by_book[b]))
print()
for f in FAMILY_PATHS:
    print(f"{f:28} reading path: {' '.join(map(str, reading(f))) or 'none given'}")
