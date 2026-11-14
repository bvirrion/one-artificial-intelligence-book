"""The same comparison within one place, each posting's range for California, New York or
Washington state; and what the pooled count had mixed in (other US places, other money)."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FAMILIES = ["research scientist", "research engineer", "software engineering",
            "infrastructure and systems", "applied AI and data science",
            "business and operations"]
TOP = "SF, NY, Seattle"                          # the tables' name for the three states


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def quantile(bands, q):
    seen = 0
    for b in sorted(bands):
        seen += bands[b]
        if seen >= q * sum(bands.values()):
            return b


rows, med = load("jobs_pay_bands.csv"), {}
print(f"{'family':30}{'ranges':>7}{'lower q.':>9}{'median':>9}{'upper q.':>9}"
      f"{'other US':>10}{'not $':>7}")
for f in FAMILIES:
    b, other = Counter(), Counter()
    for r in (r for r in rows if r["family"] == f):
        if r["rule"] == TOP:
            b[int(r["band_k"])] += int(r["postings"])
        elif (r["tier"], r["currency"]) != (TOP, "USD"):
            other["USD" if r["currency"] == "USD" else "not $"] += int(r["postings"])
    med[f] = (qs := [quantile(b, q) for q in (.25, .5, .75)])[1]
    print(f"{f:30}{sum(b.values()):7}" + "".join(f"{x:9}" for x in qs)
          + f"{other['USD']:10}{other['not $']:7}")
r = med["research engineer"] / med["software engineering"] - 1
print(f"research engineers over software engineers at the median: {r:+.0%}")
