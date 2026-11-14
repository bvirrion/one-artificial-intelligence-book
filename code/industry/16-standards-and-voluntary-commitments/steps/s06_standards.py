"""What a management-system standard and a risk framework ask for, by their own
structure: the AI RMF's functions, the Generative AI Profile's risks and actions, and
ISO/IEC 42001's clauses."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("standards.csv")
fn = [r for r in rows if r["part"] == "function"]
acts = {r["name"]: int(r["count"]) for r in rows if r["part"] == "actions"}
print(f"{'AI RMF 1.0':12} {'categories':>10} {'subcats':>8}   {'GAI profile actions':>19}")
for r in fn:
    cat, sub = map(int, r["count"].split(";"))
    print(f"{r['name']:12} {cat:10} {sub:8}   {acts[r['name']]:19}")
print(f"{'total':12} {sum(int(r['count'].split(';')[0]) for r in fn):10}",
      f"{sum(int(r['count'].split(';')[1]) for r in fn):8}   {sum(acts.values()):19}")
risks = next(r for r in rows if r["part"] == "risks")
names = [n.strip() for n in risks["name"].split(";")]
print(f"\nGAI profile: {risks['count']} risks")
for i in range(0, len(names), 2):
    print("  " + "; ".join(names[i:i + 2]))
print("\nISO/IEC 42001 clauses named in NIST's crosswalk:")
for r in (r for r in rows if r["part"] == "clause"):
    print(f"  {r['name']:24} {r['count'].replace(';', ' ')}")
annex = next(r for r in rows if r["part"] == "annex")
print(f"  annex {annex['name']}: {annex['count']} items of guidance cited")
