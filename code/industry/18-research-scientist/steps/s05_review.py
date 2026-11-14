"""Who reviews, and how consistently. Reviewers per submission where a venue states both,
then the two NeurIPS experiments in which a tenth of the papers went to two committees."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


print(f"{'venue':8}{'year':>5}{'submitted':>11}{'reviewers':>11}{'per paper':>11}")
for r in load("venues.csv"):
    if r["submissions"] and r["reviewers"]:
        k = int(r["reviewers"]) / int(r["submissions"])
        print(f"{r['venue']:8}{r['year']:>5}{r['submissions']:>11}{r['reviewers']:>11}",
              f"{k:10.2f}")
print()
for e in load("consistency.csv"):
    n, both = int(e["papers"]), int(e["both_accept"])
    a1, a2 = both + int(e["first_only"]), both + int(e["second_only"])
    split = int(e["first_only"]) + int(e["second_only"])
    p = (a1 + a2) / (2 * n)
    print(f"NeurIPS {e['year']}: {n} papers seen twice; committees accept {a1} and {a2}",
          f"({p:.1%} on average)")
    print(f"  decisions differ on {split} ({split / n:.1%});",
          f"by chance alone {2 * p * (1 - p):.1%}")
    print("  of a committee's accepted papers, the other accepts",
          f"{both / a1:.0%} and {both / a2:.0%}")
