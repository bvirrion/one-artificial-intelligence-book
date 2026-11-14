"""Posted base-salary ranges by family, each posting's first stated range pooled, as a
reader of the boards would collect them. Counts are of postings in $10,000 bands of a
range's midpoint; a quartile is printed as its band's lower edge, in thousands."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FAMILIES = ["research scientist", "research engineer", "software engineering",
            "infrastructure and systems", "applied AI and data science",
            "business and operations"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def quantile(bands, q):
    total, seen = sum(bands.values()), 0
    for b in sorted(bands):
        seen += bands[b]
        if seen >= q * total:
            return b


def bands_of(rule, family):
    c = Counter()
    for r in load("jobs_pay_bands.csv"):
        if r["rule"] == rule and r["family"] == family:
            c[int(r["band_k"])] += int(r["postings"])
    return c


print(f"{'family':30}{'ranges':>7}{'lower q.':>9}{'median':>9}{'upper q.':>9}")
for f in FAMILIES:
    b = bands_of("first stated", f)
    qs = [quantile(b, q) for q in (.25, .5, .75)]
    print(f"{f:30}{sum(b.values()):7}" + "".join(f"{x:9}" for x in qs))
re_, se = (quantile(bands_of("first stated", f), .5) for f in FAMILIES[1:3])
print(f"research engineers over software engineers at the median: {re_ / se - 1:+.0%}")
