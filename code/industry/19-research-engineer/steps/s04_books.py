"""Each team's qualification sentences against the series: a sentence is covered when
it names a keyword that keyword_books.csv maps to a book; the books each team reaches."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TEAMS = ["pretraining", "post-training", "evaluation", "infrastructure", "safety"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


m = {(r["team"], r["measure"]): int(r["lines"]) for r in load("jobs_team_lines.csv")}
print(f"{'team':16}{'sentences':>10}{'covered':>9}   books reached most (share)")
for t in TEAMS:
    n = m[t, "lines"]
    books = [(int(k[5:]), v) for (u, k), v in m.items() if u == t and k[:4] == "book"]
    books.sort(key=lambda bv: (-bv[1], bv[0]))
    top = ", ".join(f"B{b} {v / n:.0%}" for b, v in books[:4])
    print(f"{t:16}{n:10}{m[t, 'covered'] / n:9.0%}   {top}")
n = sum(m[t, "lines"] for t in TEAMS)
k = sum(m[t, "covered"] for t in TEAMS)
print(f"{'all':16}{n:10}{k / n:9.0%}")
