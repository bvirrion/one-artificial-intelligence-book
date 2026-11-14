"""Exercise 3: the audit's first definition of a step, every .py file in steps/, against the one it
uses now, the numbered step files in any of four languages; read from this working tree. Projects
where the two differ, with the files that make the difference."""
import sys
from pathlib import Path

from common import step

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/industry/22-building-a-public-record/derive"))
from audit_record import step_files  # noqa: E402

s = step("s01_inventory.py")
for r in s["rows"]:
    folder = ROOT / "code" / r["slug"] / r["chapter"]
    first = {p.name for p in (folder / "steps").glob("*.py")}
    now = {p.name for p in step_files(folder)}
    if first != now:
        kinds = sorted({p.rsplit(".", 1)[1] for p in now - first})
        print(f"book {r['book']:>2} {r['chapter'][:40]:40} first {len(first):>2}, now {len(now):>2}, "
              f"outputs {r['outputs']:>2}")
        if first - now:
            print("    a .py file that is not a step:", ", ".join(sorted(first - now)))
        if kinds:
            print("    steps the first count missed:", ", ".join(kinds))
print("projects with one output per step:", sum(r["outputs"] == r["steps"] for r in s["rows"]),
      "of", len(s["rows"]))
