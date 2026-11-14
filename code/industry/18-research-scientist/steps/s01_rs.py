"""The research postings of chapter 17's five boards, by firm, and the evidence their
qualification lists ask for: publications, named venues, a research record, open source,
years of experience, a degree."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FAMILIES = ["research scientist", "research engineer"]
EVIDENCE = ["publications", "named venues", "research record", "open source",
            "years of experience", "a degree"]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def total(rows, **match):
    return sum(int(r["postings"]) for r in rows if all(r[k] == v for k, v in match.items()))


fam = load("jobs_families.csv")
ev = load("jobs_evidence.csv")
firms = list(dict.fromkeys(r["firm"] for r in fam))
print(f"{'':20}" + "".join(f"{f:>10}" for f in firms) + f"{'all':>6}")
for x in FAMILIES:
    n = [total(fam, firm=f, family=x) for f in firms]
    print(f"{x:20}" + "".join(f"{v:10}" for v in n) + f"{sum(n):6}")
print(f"\n{'qualifications ask for':22}" + "".join(f"{x:>20}" for x in FAMILIES))
for k in EVIDENCE:
    share = [total(ev, family=x, evidence=k) / total(fam, family=x) for x in FAMILIES]
    print(f"{k:22}" + "".join(f"{v:20.0%}" for v in share))
edu = total(ev, evidence="minimum education: bachelor's or equivalent")
ant = sum(total(fam, firm="Anthropic", family=x) for x in FAMILIES)
print(f"\nAnthropic research postings with a minimum of a bachelor's or equivalent: {edu}",
      f"of {ant}")
