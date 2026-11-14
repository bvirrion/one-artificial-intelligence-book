"""What each group's qualifications name: the applied sub-families against the research
families and software engineering. A posting counts once per category."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SHORT = {"data science": "data sci", "forward deployed": "FDE",
         "applied AI engineer": "applied", "architects and solutions": "architect",
         "deployment and customer success": "deploy", "research": "research",
         "software engineering": "software"}


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("jobs_applied_profiles.csv")
groups = list(dict.fromkeys(r["group"] for r in rows))
cats = list(dict.fromkeys(r["category"] for r in rows))
share = {(r["group"], r["category"]): 100 * int(r["postings"]) / int(r["group_postings"])
         for r in rows}
size = {r["group"]: int(r["group_postings"]) for r in rows}
print(f"{'':20}" + "".join(f"{SHORT[g]:>10}" for g in groups))
print(f"{'postings':20}" + "".join(f"{size[g]:10}" for g in groups))
for c in cats:
    print(f"{c[:20]:20}" + "".join(f"{share[g, c]:9.0f}%" for g in groups))
applied = groups[:5]
for c in ("customers", "research"):
    a = sum(share[g, c] * size[g] for g in applied) / sum(size[g] for g in applied)
    print(f"{c}: applied {a:.0f}%, research {share['research', c]:.0f}%")
