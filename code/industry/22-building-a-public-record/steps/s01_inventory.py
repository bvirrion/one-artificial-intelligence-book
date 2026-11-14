"""The project chapters of this series' committed books, as a clean copy of the last commit
holds them: per book, the projects and what their folders contain."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("record_audit.csv")
n = Counter()
for r in rows:
    for k in ("steps", "outputs", "test_files", "test_functions", "readme"):
        n[r["slug"], k] += int(r[k])
    n[r["slug"], "projects"] += 1
cols = ["projects", "steps", "outputs", "test_files", "test_functions", "readme"]
heads = ["projects", "steps", "outputs", "test files", "functions", "README"]
print(f"{'book':24}" + "".join(f"{h:>11}" for h in heads))
for slug in dict.fromkeys(r["slug"] for r in rows):
    book = next(r["book"] for r in rows if r["slug"] == slug)
    print(f"{book:>2} {slug:21}" + "".join(f"{n[slug, c]:11}" for c in cols))
slugs = {r["slug"] for r in rows}
print(f"{'all':24}" + "".join(f"{sum(n[s, c] for s in slugs):11}" for c in cols))
print("commit audited:", load("record_runs.csv")[0]["commit"])
