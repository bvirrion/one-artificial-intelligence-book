"""A first audit, by counting: a project is tested if its folder holds a test file, has
results if it holds captured outputs, and names its seeds if a step mentions one."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("record_audit.csv")
checks = {"README": lambda r: int(r["readme"]) > 0,
          "tested": lambda r: int(r["test_files"]) > 0,
          "results captured": lambda r: int(r["outputs"]) > 0,
          "seeds named": lambda r: int(r["steps_with_seed"]) > 0}
for name, ok in checks.items():
    k = sum(ok(r) for r in rows)
    print(f"{name:18} {k:3} of {len(rows)} projects")
print("verdict: every project tested" if all(checks["tested"](r) for r in rows)
      else "verdict: some projects untested")
