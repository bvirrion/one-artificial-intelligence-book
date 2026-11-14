"""Stage 2: a target role. Its requirement lines are the keywords of chapter 17's table
that at least 10 % of the family's postings name in their qualifications; each line's
weight is that share. The family is research engineer; the threshold is our choice."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FAMILY, THRESHOLD = "research engineer", 0.10


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def target(family=FAMILY, threshold=THRESHOLD):
    n = sum(int(r["with_qualifications"]) for r in load("jobs_families.csv")
            if r["family"] == family)
    named = Counter()
    for r in load("jobs_keywords.csv"):
        if r["family"] == family and r["where"] == "qualifications":
            named[r["keyword"]] += int(r["postings"])
    return n, {k: v / n for k, v in named.most_common() if v / n >= threshold}


n, lines = target()
print(f"{FAMILY}: {n} postings with qualifications; {len(lines)} lines named by >= 10%")
for k, w in lines.items():
    print(f"  {k:22} {w:4.0%}")
