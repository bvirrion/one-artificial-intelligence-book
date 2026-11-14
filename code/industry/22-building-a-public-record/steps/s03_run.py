"""A second audit, by running: each project's tests on the clean copy, the reference tests
deselected, one project at a time, five minutes each at most. A test file that runs nothing,
or fails, is not evidence."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


runs = load("record_runs.csv")
status = Counter(r["status"] for r in runs)
print("projects by result:", ", ".join(f"{s} {k}" for s, k in status.most_common()))
for r in runs:
    if r["status"] != "passed":
        print(f"  book {r['book']:>2} {r['chapter'][:40]:40} {r['status']:11}"
              f" passed {r['passed']}, failed {r['failed']}")
passed = sum(int(r["passed"]) for r in runs)
desel = sum(int(r["deselected"]) for r in runs)
print(f"tests run and passed {passed}; reference tests deselected {desel}")
minutes = Counter(r["minutes"] for r in runs)
print("minutes per project:", ", ".join(f"{m}: {k}" for m, k in sorted(minutes.items())))
