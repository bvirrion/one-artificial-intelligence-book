"""Stage 2, continued: which projects cover which lines. A project covers a line if the
line's pattern in chapter 17's keyword table matches its title or description, or if its
book is one the table sends the line to; Python is covered by every project, since the
series' code is Python. A rule, not a review: its mistakes are listed by exercise 2."""
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


KEYWORDS = {r["keyword"]: r for r in load("keyword_books.csv")}


def covers(p, keyword):
    k = KEYWORDS[keyword]
    if keyword == "python":
        return True
    books = {int(b) for b in k["books"].split(";") if b}
    text = f"{p['title']} {p['description']}"
    return int(p["book"]) in books or bool(re.search(k["pattern"], text, re.I))


projects = load("series_projects.csv")
n = Counter({k: sum(covers(p, k) for p in projects) for k in KEYWORDS})
print(f"{'keyword':22} projects covering it")
for k, c in sorted(n.items(), key=lambda x: -x[1]):
    print(f"  {k:22} {c:3}")
print(f"lines no project covers: {', '.join(k for k, c in n.items() if c == 0)}")
