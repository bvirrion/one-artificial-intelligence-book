"""Each applied sub-family's qualification sentences against the books, through chapter 17's
keyword table and then with the applied synonym table (ours, typed from the outline)."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BOOKS = ["5", "11", "15", "16"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


lines = {(r["subfamily"], r["measure"]): int(r["sentences"])
         for r in load("jobs_applied_lines.csv")}
books = {(r["subfamily"], r["rule"], r["book"]): int(r["sentences"])
         for r in load("jobs_applied_books.csv")}
print(f"{'table > with synonyms':32}{'covered':>12}"
      + "".join(f"{'B' + b:>11}" for b in BOOKS))
for s in dict.fromkeys(s for s, _ in lines):
    n = lines[s, "sentences"]
    cells = [(lines[s, "keyword table"], lines[s, "with synonyms"])]
    cells += [(books.get((s, "keyword table", b), 0), books.get((s, "with synonyms", b), 0))
              for b in BOOKS]
    print(f"{s:32}" + "".join(f"{a / n:4.0%} > {c / n:4.0%}" for a, c in cells))
syn = {r["term"]: (r["book"], r["chapter"]) for r in load("applied_synonyms.csv")}
rescue = Counter()
for r in load("jobs_applied_rescue.csv"):
    rescue[r["synonym"]] += int(r["sentences"])
print("\nsynonyms that reach most sentences the table missed:")
for t, k in rescue.most_common(7):
    print(f"  {t:20} Book {syn[t][0]:3} ch. {syn[t][1][:34]:34} {k:4}")
