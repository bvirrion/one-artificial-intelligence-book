"""Map each sub-family's qualification sentences to the series with chapter 17's keyword
table, and look at the three systems books: 7 (hardware, kernels and compilers),
8 (distributed training) and 10 (inference)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SUBS = ["kernels, compilers and performance", "inference and serving",
        "infrastructure and platforms"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


lines = {(r["subfamily"], r["measure"]): int(r["sentences"])
         for r in load("jobs_systems_lines.csv")}
books = {(r["subfamily"], r["rule"], r["book"]): int(r["sentences"])
         for r in load("jobs_systems_books.csv")}


def report(rule):
    print(f"{'sub-family':36}{'sentences':>10}{'covered':>9}{'B7':>7}{'B8':>7}{'B10':>7}")
    for s in SUBS:
        n = lines[s, "sentences"]
        b = [books.get((s, rule, k), 0) / n for k in ("7", "8", "10")]
        print(f"{s:36}{n:10}{lines[s, rule] / n:9.0%}" + "".join(f"{x:7.0%}" for x in b))


report("keyword table")
