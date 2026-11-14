"""Official occupational statistics for the United States, May 2025, as the Bureau of Labor
Statistics' Occupational Outlook Handbook prints them: wages of whole occupations, not of
any firm or person."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("occupations.csv")
v = {(r["occupation"], r["measure"]): int(r["value"]) for r in rows}
occ = list(dict.fromkeys(r["occupation"] for r in rows))
for o in occ:
    soc = next(r["soc"] for r in rows if r["occupation"] == o)
    p10, p50, p90 = (v[o, f"annual wage {k}"] for k in ("10th percentile", "median",
                                                         "90th percentile"))
    print(f"{o} ({soc}): about {v[o, 'jobs in 2025 (about)']:,} jobs")
    print(f"  10th percentile ${p10:,}, median ${p50:,}, 90th ${p90:,};",
          f"90th/10th = {p90 / p10:.2f}")
    for (oo, m), x in v.items():
        if oo == o and m.startswith("median in"):
            print(f"  {m}: ${x:,} ({x / p50 - 1:+.0%} on the median)")
a, b = (v[o, "annual wage median"] for o in occ)
jobs = [v[o, "jobs in 2025 (about)"] for o in occ]
print(f"\nresearch scientists' median over developers': {b / a - 1:+.1%};",
      f"jobs ratio {jobs[0] / jobs[1]:.0f} to 1")
